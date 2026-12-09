use std::cell::RefCell;
use std::collections::HashMap;
use std::future::Future;
use std::mem;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use maki_lua_macro::{lua_fn, lua_table};
use mlua::{Function, Lua, MultiValue, Result as LuaResult, Table, Value};

use crate::api::tool::permission_keys;
use crate::api::util::dispatch::{DepthGuard, Reentry, call_swallowing};
use crate::plugin_permissions::{Ceiling, Permission, PluginPermissions, grant_hint};

const HOST_PREFIX: &str = "tool.";
const UI_PREFIX: &str = "ui.";
const AGENT_PREFIX: &str = "agent.";
const PERMISSION_PREFIX: &str = "permission.";
const DECLARE_SLOT: &str = "declare_slot";
pub(crate) const UNGRANTED_PRICE_ERR: &str = "which this plugin was not granted";
const HOST_PREFIXES: [&str; 4] = [HOST_PREFIX, UI_PREFIX, AGENT_PREFIX, PERMISSION_PREFIX];

const SEAM: &str = "slot";

#[derive(Clone)]
pub(crate) struct SlotLayer {
    pub plugin: Arc<str>,
    pub func: Function,
    pub ceiling: Option<Ceiling>,
}

pub(crate) type SlotPrice = Option<Arc<[Permission]>>;

#[derive(Debug)]
pub(crate) enum LayerCost<'a> {
    Total,
    Named(&'a [Permission]),
}

impl LayerCost<'_> {
    pub(crate) const TOTAL: Self = Self::Total;

    pub(crate) fn missing<'b>(
        &'b self,
        granted: &'b PluginPermissions,
    ) -> impl Iterator<Item = Permission> + 'b {
        granted.lacking().filter(|&perm| self.charges(perm))
    }

    pub(crate) fn is_free(&self) -> bool {
        self.missing(&PluginPermissions::denied()).next().is_none()
    }

    fn charges(&self, perm: Permission) -> bool {
        match *self {
            Self::Total => true,
            Self::Named(needed) => needed.contains(&perm),
        }
    }
}

/// `owner: None` means orphan fillers: `set_slot` ran before the owner's
/// `declare_slot`. They wait here and attach once the owner declares, and what
/// each of them is entitled to is weighed when the chain fires, so the order
/// the two plugins loaded in never decides anything.
///
/// `owner` and `capability` outlive the owner's unload; only `default` clears.
/// Were the name freed with them, unloading a plugin would let anyone
/// re-declare its slot at a price of their own and inherit the layers, and the
/// callers, that trusted the old one.
#[derive(Default)]
pub(crate) struct SlotEntry {
    pub owner: Option<Arc<str>>,
    pub capability: SlotPrice,
    pub default: Option<Function>,
    pub layers: Vec<SlotLayer>,
}

#[derive(Default)]
pub(crate) struct SlotStore {
    pub slots: HashMap<String, SlotEntry>,
}

impl SlotStore {
    pub fn clear_plugin(&mut self, plugin: &str) {
        for entry in self.slots.values_mut() {
            entry.layers.retain(|l| l.plugin.as_ref() != plugin);
            if entry.owner.as_deref() == Some(plugin) {
                entry.default = None;
            }
        }
        self.slots
            .retain(|_, e| e.owner.is_some() || !e.layers.is_empty());
    }
}

/// Each layer gets a fresh single-shot `prev`. Calling it twice, or after
/// the layer already returned, throws instead of running the rest of the
/// chain again: the states make double execution impossible by shape.
enum PrevState {
    Armed,
    Running,
    Done(LuaResult<MultiValue>),
    Expired,
}

type PrevCell = Arc<Mutex<PrevState>>;

fn take_state(cell: &PrevCell, next: PrevState) -> PrevState {
    mem::replace(&mut cell.lock().expect("prev state poisoned"), next)
}

fn set_state(cell: &PrevCell, state: PrevState) {
    *cell.lock().expect("prev state poisoned") = state;
}

type DelegationFn = Box<dyn Fn(&SlotLayer, LayerCost<'_>, &str) -> bool>;

thread_local! {
    /// Lives on the Lua runtime thread, installed by the runtime because only
    /// it knows what each loaded plugin currently holds. A thread without one
    /// has no grants to weigh a layer against, so nothing foreign gets through.
    static LAYER_DELEGATION: RefCell<Option<DelegationFn>> = const { RefCell::new(None) };
}

pub(crate) fn set_layer_delegation(f: impl Fn(&SlotLayer, LayerCost<'_>, &str) -> bool + 'static) {
    LAYER_DELEGATION.with(|c| *c.borrow_mut() = Some(Box::new(f)));
}

fn delegated(layer: &SlotLayer, cost: LayerCost<'_>, slot: &str) -> bool {
    LAYER_DELEGATION.with(|c| {
        c.borrow()
            .as_ref()
            .is_some_and(|gate| gate(layer, cost, slot))
    })
}

/// Which layers may steer a plugin-declared chain, answered every time it
/// fires rather than when a layer registered, so a reload that narrows a grant
/// lands on the very next call and a layer registered before its slot existed
/// is weighed once the slot does.
///
/// The owner steers its own chain for free. Anyone else pays what the owner
/// priced the slot at: the capabilities it named, all of them at once, or
/// every permission if it named none. One denied is dropped from the chain and
/// its plugin warned once per gap, never an error, because a layer is an
/// opinion about a call and never a precondition for making it.
fn entitled_layers(
    name: &str,
    owner: &str,
    price: &SlotPrice,
    layers: Arc<[SlotLayer]>,
) -> Arc<[SlotLayer]> {
    let entitled = |layer: &SlotLayer| {
        if layer.plugin.as_ref() == owner {
            return true;
        }
        let cost = match price {
            None => LayerCost::TOTAL,
            Some(needed) => LayerCost::Named(needed),
        };
        delegated(layer, cost, name)
    };
    if layers.iter().all(&entitled) {
        return layers;
    }
    layers.iter().filter(|l| entitled(l)).cloned().collect()
}

fn slot_store_mut(lua: &Lua) -> LuaResult<mlua::AppDataRefMut<'_, SlotStore>> {
    lua.app_data_mut::<SlotStore>()
        .ok_or_else(|| mlua::Error::runtime("slot store not initialized"))
}

#[derive(Clone)]
struct Chain {
    lua: Lua,
    name: Arc<str>,
    default: Function,
    layers: Arc<[SlotLayer]>,
}

fn make_prev(chain: &Chain, rest: usize, state: &PrevCell) -> LuaResult<Function> {
    let owned = chain.clone();
    let state = Arc::clone(state);
    chain.lua.create_async_function(move |_, args: MultiValue| {
        let chain = owned.clone();
        let state = Arc::clone(&state);
        async move {
            match take_state(&state, PrevState::Running) {
                PrevState::Armed => {
                    let r = invoke_chain(chain, rest, args).await;
                    set_state(&state, PrevState::Done(r.clone()));
                    r
                }
                prior => {
                    let what = match prior {
                        PrevState::Expired => "expired",
                        _ => "already consumed",
                    };
                    set_state(&state, prior);
                    Err(mlua::Error::runtime(format!(
                        "prev for slot '{}' {what}",
                        chain.name
                    )))
                }
            }
        }
    })
}

/// Runs the chain so everything below a layer executes exactly once.
///
/// `idx` is the number of layers left; layer `idx - 1` runs with a fresh
/// single-shot `prev` that continues the chain. The `(default, layers)`
/// snapshot cannot race an unload: all Lua runs on the runtime thread and
/// unloads arrive through the request channel.
///
/// Layers may park, which is what lets one shell out or read a file before it
/// decides. They run in the caller's task ([`call_swallowing`]), so the
/// caller's cancellation and deadline reach the layers producing its answer.
///
/// When a layer errors, its `prev` state tells us how far it got:
/// - never called `prev`: skip the broken layer, run the rest with the
///   layer's own input
/// - called `prev`: the rest already ran, so return the stored outcome
///   rather than re-running it
///
/// Errors from the default propagate unwrapped: the default is the owner's
/// own function, same as any local call.
fn invoke_chain(
    chain: Chain,
    idx: usize,
    args: MultiValue,
) -> Pin<Box<dyn Future<Output = LuaResult<MultiValue>> + Send>> {
    Box::pin(async move {
        let Some(layer) = idx.checked_sub(1).map(|i| chain.layers[i].clone()) else {
            return chain.default.call_async(args).await;
        };
        let state: PrevCell = Arc::new(Mutex::new(PrevState::Armed));
        let prev = make_prev(&chain, idx - 1, &state)?;
        let mut layer_args = args.clone();
        layer_args.push_front(Value::Function(prev));
        let result =
            call_swallowing::<MultiValue>(&layer.func, layer_args, &chain.name, &layer.plugin)
                .await;
        match (result, take_state(&state, PrevState::Expired)) {
            (Some(r), _) => Ok(r),
            (None, PrevState::Done(r)) => r,
            (None, PrevState::Armed) => invoke_chain(chain, idx - 1, args).await,
            (None, PrevState::Running | PrevState::Expired) => Err(mlua::Error::runtime(format!(
                "prev for slot '{}' left in inconsistent state",
                chain.name
            ))),
        }
    })
}

type Snapshot = (
    Option<Arc<str>>,
    Option<Function>,
    SlotPrice,
    Arc<[SlotLayer]>,
);

fn snapshot(lua: &Lua, name: &str) -> Option<Snapshot> {
    let store = lua.app_data_ref::<SlotStore>()?;
    let entry = store.slots.get(name)?;
    Some((
        entry.owner.clone(),
        entry.default.clone(),
        entry.capability.clone(),
        entry.layers.as_slice().into(),
    ))
}

/// The one way into [`invoke_chain`], so no caller can start a chain without
/// the depth bound that stops a layer from re-entering its own seam forever.
async fn run_chain(
    lua: &Lua,
    name: Arc<str>,
    default: Function,
    layers: Arc<[SlotLayer]>,
    args: MultiValue,
) -> LuaResult<MultiValue> {
    let _guard = DepthGuard::enter(lua, SEAM, &name, Reentry::Task).map_err(|_| {
        mlua::Error::runtime(format!(
            "slot '{name}' exceeded max depth (recursive filler? call prev instead)"
        ))
    })?;
    let depth = layers.len();
    let chain = Chain {
        lua: lua.clone(),
        name,
        default,
        layers,
    };
    invoke_chain(chain, depth, args).await
}

/// The callable closes over `name` only and reads the store on every call,
/// so a handle given out before a reload keeps working after it.
fn make_callable(lua: &Lua, name: String) -> LuaResult<Function> {
    let name: Arc<str> = Arc::from(name.as_str());
    lua.create_async_function(move |lua, args: MultiValue| {
        let name = Arc::clone(&name);
        async move {
            let (owner, default, price, layers) = snapshot(&lua, &name)
                .and_then(|(owner, default, price, layers)| Some((owner?, default?, price, layers)))
                .ok_or_else(|| mlua::Error::runtime(format!("slot '{name}' is not declared")))?;
            let layers = entitled_layers(&name, &owner, &price, layers);
            run_chain(&lua, name, default, layers, args).await
        }
    })
}

/// Create a named extension point owned by your plugin. You provide a
/// {default} function, and other plugins can wrap it with layers using
/// `set_slot`. The returned callable runs the full chain: outermost layer
/// first, then inward, ending at {default}.
///
/// {opts} prices what a layer from another plugin pays to steer your chain.
/// You set it, because you are the only one who knows what your default does
/// with the arguments it is handed. Pass `{ capability = { "net" } }` to
/// charge the permissions you name, all of them at once; `{ capability = {} }`
/// to let anyone layer for free, which is the honest price for a slot whose
/// arguments are inert; or leave {opts} out to charge every permission. You
/// can only name permissions your own plugin holds.
///
/// Throws if another plugin already owns a slot with the same {name}, or
/// if {name} starts with `"tool."`, `"ui."`, `"agent."`, or `"permission."`,
/// which the host fires itself.
/// The name stays yours across an unload: nobody else can take it over, or
/// re-declare it cheaper, while maki runs.
///
/// The chain is async: the default and every layer may park (`maki.fs.*`,
/// `maki.fn.jobwait`, `maki.agent.call_tool`, ...), and so does the
/// returned callable. Call it from a tool handler, a command, or an
/// autocmd, rather than from a `header` or `restore` function, which
/// cannot wait. The chain runs in your task, so cancelling the caller
/// cancels the layers it is waiting on.
///
/// @param name string Unique slot name, e.g. `"myplugin.render"`.
/// @param default function Default implementation, called when no layers wrap it.
/// @param opts table|nil `{ capability = { "net", ... } }`: what a layer from another plugin pays.
/// @return (function) Callable that dispatches through all layers.
/// @example
/// -- anyone may layer this one: it only uppercases the text it is given
/// local render = maki.api.declare_slot("myplugin.render", function(text)
///   return text:upper()
/// end, { capability = {} })
/// print(render("hello")) -- HELLO
#[lua_fn]
fn declare_slot(
    lua: &Lua,
    #[ctx] plugin: Arc<str>,
    #[ctx] permissions: PluginPermissions,
    name: String,
    default: Function,
    opts: Option<Table>,
) -> LuaResult<Function> {
    if let Some(prefix) = HOST_PREFIXES.iter().find(|p| name.starts_with(**p)) {
        return Err(mlua::Error::runtime(format!(
            "slot '{name}' is host owned: the '{prefix}' prefix is reserved for slots maki \
             fires itself. Layer one with maki.api.set_slot('{name}', ...), or declare yours \
             under a name of your own, e.g. '{plugin}.{}'",
            name.trim_start_matches(prefix)
        )));
    }
    let capability = parse_capability(opts.as_ref(), DECLARE_SLOT, &name, &permissions.now(lua))?;
    {
        let mut store = slot_store_mut(lua)?;
        let entry = store.slots.entry(name.clone()).or_default();
        // A dormant entry (owner set, no default) is the owner's own name
        // waiting out an unload, so only its owner reclaims it, and a second
        // live declaration is still the mistake it always was.
        if let Some(prior) = &entry.owner
            && (entry.default.is_some() || prior.as_ref() != plugin.as_ref())
        {
            return Err(mlua::Error::runtime(format!(
                "slot '{name}' already declared by '{prior}'"
            )));
        }
        entry.owner = Some(Arc::clone(&plugin));
        entry.capability = capability;
        entry.default = Some(default);
    }
    make_callable(lua, name)
}

/// The Lua list `get_slots` reports for `capability` and `get_tool` for
/// `permission`, so both read back in one shape.
pub(crate) fn permission_list(
    lua: &Lua,
    permissions: impl IntoIterator<Item = Permission>,
) -> LuaResult<Table> {
    lua.create_sequence_from(permissions.into_iter().map(Permission::manifest_key))
}

/// The price the owner set in `opts.capability` for what other plugins pay,
/// weighed against what the owner itself holds: a plugin cannot
/// price its slot or action in a capability it was never granted, the same
/// rule `register_tool` applies to the capability a tool exposes. Otherwise a
/// denied plugin could mint a toll booth on reach it has no claim to.
pub(crate) fn parse_capability(
    opts: Option<&Table>,
    api: &str,
    name: &str,
    permissions: &PluginPermissions,
) -> LuaResult<SlotPrice> {
    let Some(opts) = opts else {
        return Ok(None);
    };
    let declared = match opts.get::<Value>("capability")? {
        Value::Nil => return Ok(None),
        Value::Table(declared) => declared,
        _ => {
            return Err(mlua::Error::runtime(format!(
                "{api}: '{name}' must give 'capability' as a list of permission names, \
                 e.g. {{ capability = {{ \"net\" }} }} (valid: {})",
                permission_keys()
            )));
        }
    };
    let mut priced: Vec<Permission> = Vec::new();
    for key in declared.sequence_values::<String>() {
        let key = key?;
        let permission = Permission::from_key(&key).ok_or_else(|| {
            mlua::Error::runtime(format!(
                "{api}: '{name}' lists unknown permission '{key}' in 'capability' (valid: {})",
                permission_keys()
            ))
        })?;
        if !permissions.is_allowed(permission) {
            return Err(mlua::Error::runtime(format!(
                "{api}: '{name}' lists '{permission}' in 'capability', {UNGRANTED_PRICE_ERR}. {}",
                grant_hint(&[permission])
            )));
        }
        if !priced.contains(&permission) {
            priced.push(permission);
        }
    }
    Ok(Some(priced.into()))
}

/// Add a layer around an existing (or future) slot. Layers wrap the
/// default from the outside in. Each layer receives `prev` as its
/// first argument. Call `prev(...)` to continue down the chain.
/// Calling `prev` more than once throws.
///
/// You can call this before the owner runs `declare_slot`. The layer
/// is queued and attached when the slot is declared.
///
/// A layer may park, and one that throws is skipped: the chain continues
/// as if it had returned `prev(...)` untouched, so a broken layer never
/// takes the seam down with it.
///
/// Layers wrap in registration order, so the last one registered runs
/// first and sees the value before the others do.
///
/// Maki fires two slots around the plan form, both with
/// `ev = { path, session }`. `ui.plan_form.actions` asks for the form's
/// menu, and `ui.plan_form` asks whether the form opens at all. Both are
/// documented under [maki.plan](/docs/lua-api/#maki-plan).
///
/// Maki fires two slots per tool itself: `tool.<name>.input` before
/// permissions look at the call, and `tool.<name>.output` on the text it
/// produced. Both take `function(prev, value, ctx)` and answer with a
/// table to replace the value, nothing to leave it alone, or
/// `nil, reason` to stop the call. An input layer can also answer
/// `value, { ask = reason }` to make the user approve the call. Name the
/// tool `*` (`tool.*.input`) to wrap every tool. What a layer costs is in
/// the [Hooks price table](/docs/hooks/#rules).
///
/// The agent loop fires `agent.user_message`, `agent.stop`,
/// `agent.compact.before`, and `agent.compact.prepare`, with the same
/// contract. Wrapping one needs `session_read`, because each slot hands the
/// layer text the user or the model wrote. It also needs `agent` and
/// `session_write`, what sending a prompt needs, because the layer steers the
/// agent. See [Hooks](/docs/hooks/).
///
/// `permission.prompt` fires where the permission prompt would show, with
/// the prompt as its default. A layer takes `function(prev, req, ctx)` and
/// answers `{ decision = "allow" }` or `{ decision = "deny", guidance = … }`,
/// or passes the call on with `prev(req, ctx)`. A verdict decides that one call
/// and records no rule, and an escalated call (`ask`) is never offered to a
/// layer. It costs what a layer on the same call does. See
/// [Hooks](/docs/hooks/#permission-prompt).
///
/// Wrapping a slot another plugin declared steers a chain that plugin's
/// callers trust, so it costs whatever the owner priced it at in
/// `declare_slot`: the capabilities it named, every permission if it named
/// none, or nothing at all if it declared its arguments inert. Layering a slot
/// you declared yourself is free. Like the `tool.*` slots, this is decided
/// when the chain fires: the call skips a layer that is not entitled and
/// carries on, and a reload that changes what you hold takes effect on the
/// next call. A layer set inside an
/// [action](#maki-api-register_action) callback is weighed against the
/// action's price too.
///
/// @param name string Slot name to wrap.
/// @param wrapper function Layer: `function(prev, ...)`. Call `prev(...)` to continue.
/// @return
/// @example
/// maki.api.set_slot("myplugin.render", function(prev, text)
///   return prev("[" .. text .. "]")
/// end)
#[lua_fn]
fn set_slot(lua: &Lua, #[ctx] plugin: Arc<str>, name: String, wrapper: Function) -> LuaResult<()> {
    let mut store = slot_store_mut(lua)?;
    let entry = store.slots.entry(name.clone()).or_default();
    entry.layers.push(SlotLayer {
        ceiling: Ceiling::current_for(lua, &plugin),
        plugin: Arc::clone(&plugin),
        func: wrapper,
    });
    Ok(())
}

/// List all known slots and their current state. Useful for debugging
/// which plugins own or wrap each slot.
///
/// `capability` is the list of permissions a layer from another plugin pays,
/// and is absent on a slot whose owner named no price, which costs every
/// permission.
///
/// @return (table) Map of slot name to `{ owner, declared, fillers, capability }`.
/// @example
/// for name, info in pairs(maki.api.get_slots()) do
///   print(name, info.owner, info.declared)
/// end
#[lua_fn]
fn get_slots(lua: &Lua) -> LuaResult<Table> {
    let out = lua.create_table()?;
    let Some(store) = lua.app_data_ref::<SlotStore>() else {
        return Ok(out);
    };
    for (name, entry) in &store.slots {
        let info = lua.create_table()?;
        info.set("owner", entry.owner.as_deref())?;
        info.set("declared", entry.default.is_some())?;
        if let Some(priced) = &entry.capability {
            info.set("capability", permission_list(lua, priced.iter().copied())?)?;
        }
        let fillers = lua.create_table()?;
        for layer in &entry.layers {
            fillers.push(layer.plugin.as_ref())?;
        }
        info.set("fillers", fillers)?;
        out.set(name.as_str(), info)?;
    }
    Ok(out)
}

lua_table! {
    extend "maki.api" => pub(crate) fn add_slot_methods(plugin: Arc<str>, permissions: PluginPermissions), DOCS [
        declare_slot(plugin, permissions), set_slot(plugin), get_slots,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop(lua: &Lua) -> Function {
        lua.create_function(|_, ()| Ok(())).unwrap()
    }

    fn layer_set<B: FromIterator<SlotLayer>>(lua: &Lua, plugins: &[&str]) -> B {
        plugins
            .iter()
            .map(|p| SlotLayer {
                plugin: Arc::from(*p),
                func: noop(lua),
                ceiling: None,
            })
            .collect()
    }

    fn entry(lua: &Lua, owner: &str, filler_plugins: &[&str]) -> SlotEntry {
        SlotEntry {
            owner: Some(Arc::from(owner)),
            capability: None,
            default: Some(noop(lua)),
            layers: layer_set(lua, filler_plugins),
        }
    }

    #[test]
    fn clear_plugin_semantics() {
        let lua = Lua::new();
        let mut store = SlotStore::default();
        store
            .slots
            .insert("s".into(), entry(&lua, "owner", &["a", "b"]));
        store.slots.insert(
            "orphan".into(),
            SlotEntry {
                layers: layer_set(&lua, &["a"]),
                ..Default::default()
            },
        );

        store.clear_plugin("a");
        let e = &store.slots["s"];
        assert_eq!(e.layers.len(), 1, "only the cleared plugin's layer goes");
        assert_eq!(e.layers[0].plugin.as_ref(), "b");
        assert!(e.owner.is_some());
        assert!(
            !store.slots.contains_key("orphan"),
            "an entry nobody owns goes with its last layer"
        );

        store.clear_plugin("owner");
        let e = &store.slots["s"];
        assert_eq!(
            e.owner.as_deref(),
            Some("owner"),
            "the name stays claimed, so an unload cannot be waited out and the slot re-declared cheaper"
        );
        assert!(e.default.is_none(), "but the chain has nothing left to run");
        assert_eq!(e.layers.len(), 1, "foreign layer survives owner unload");
    }

    /// Stands in for the gate the runtime installs: `full` holds everything,
    /// `netonly` holds `net`, and nobody else holds anything.
    fn grant_gate() {
        set_layer_delegation(|layer, cost, _| {
            let mut granted = PluginPermissions::denied();
            match &*layer.plugin {
                "full" => granted = PluginPermissions::trusted(),
                "netonly" => granted.set(Permission::Net, true),
                _ => {}
            }
            cost.missing(&granted).next().is_none()
        });
    }

    #[test]
    fn a_named_price_reports_every_capability_missing() {
        let cost = LayerCost::Named(&[Permission::Run, Permission::Net, Permission::FsRead]);
        let mut granted = PluginPermissions::denied();
        granted.set(Permission::Net, true);
        assert_eq!(
            cost.missing(&granted).collect::<Vec<_>>(),
            [Permission::FsRead, Permission::Run]
        );
    }

    fn steering(lua: &Lua, price: SlotPrice, plugins: &[&str]) -> Vec<String> {
        entitled_layers("s", "owner", &price, layer_set(lua, plugins))
            .iter()
            .map(|l| l.plugin.to_string())
            .collect()
    }

    #[test]
    fn the_declared_price_decides_who_steers() {
        let lua = Lua::new();
        grant_gate();
        let all = &["owner", "full", "netonly", "denied"];

        assert_eq!(
            steering(&lua, None, all),
            ["owner", "full"],
            "naming no price charges every permission"
        );
        assert_eq!(
            steering(&lua, Some(Arc::from([Permission::Net])), all),
            ["owner", "full", "netonly"],
            "a named capability is the whole toll"
        );
        assert_eq!(
            steering(
                &lua,
                Some(Arc::from([Permission::Net, Permission::Run])),
                all
            ),
            ["owner", "full"],
            "naming two charges both at once"
        );
        assert_eq!(
            steering(&lua, Some(Arc::from([])), all),
            ["owner", "full", "netonly", "denied"],
            "an empty price is free for everyone"
        );
    }
}

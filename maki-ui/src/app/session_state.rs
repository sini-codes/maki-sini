use std::sync::Arc;

use maki_config::SessionDefaults;
use maki_providers::{Model, RequestOptions, ThinkingConfig, TokenUsage, settle_session};
use maki_storage::StateDir;
use maki_storage::journal::{BranchId, EventId};
use maki_storage::sessions::{SessionClaim, StoredMode};

use crate::{AppSession, OpenSession};

use super::mode::Mode;

pub(crate) struct SessionState {
    pub session: Arc<AppSession>,
    pub claim: SessionClaim,
    pub model: Model,
    pub token_usage: TokenUsage,
    pub cost: Option<f64>,
    pub subsidised_list_cost: Option<f64>,
    pub context_size: u32,
    /// This session's context window cap. `None` means the model's own
    /// window applies.
    pub context_window: Option<u32>,
    /// The model's own window, under any cap.
    catalog_context_window: u32,
    pub mode: Mode,
    pub warnings: Vec<String>,
    pub thinking: ThinkingConfig,
    pub pending_thinking: Option<ThinkingConfig>,
    /// The user picked `thinking` here, so a model switch stops following the
    /// `provider.models` entry for the model they move to.
    pub thinking_explicit: bool,
    /// What the config asks for, which a switch resolves the same way the
    /// session opening did.
    defaults: SessionDefaults,
    /// What we actually bill and send.
    pub fast: bool,
    pub pending_fast: bool,
    pub workflow: bool,
    /// Active branch ID in the v4 journal (defaults to MAIN_BRANCH_ID).
    pub active_branch: BranchId,
    /// Optional user-assigned name of the active branch (rendered as `path:<name>`).
    pub active_branch_name: Option<String>,
    /// Last known active cursor in the v4 journal.
    pub active_cursor: EventId,
    /// Tracks whether this session has durable history (nodes/archives on disk
    /// or prior turns) independently of whether `session.messages()` is empty.
    /// Checkout/rewind to virtual root (EventId = 0) keeps this true so the
    /// session and its tree/archives are never deleted.
    pub has_durable_history: bool,
    /// Pre-loaded flag indicating whether pre-compaction history exists on disk
    /// (v4 compaction records or legacy archive windows). Updated asynchronously
    /// so `restore_display` never scans disk synchronously on the UI thread.
    pub has_compaction_history: bool,
    /// Whether the journal file already exists on disk (pre-loaded off UI thread).
    pub exists_on_disk: bool,
}

/// The badge, the cost line and the request all read the same gate, so none of
/// them can advertise a mode this model lacks, or miss one it demands. Fast
/// comes back split into "on now" and "still waiting", which is the only place
/// those two bits are derived.
fn clamp(
    thinking: ThinkingConfig,
    fast: bool,
    model: &Model,
) -> (ThinkingConfig, Option<ThinkingConfig>, bool, bool) {
    let opts = RequestOptions {
        thinking,
        fast,
        ..Default::default()
    }
    .clamped(model);
    (
        opts.thinking,
        (thinking.is_enabled() && !model.supports_thinking()).then_some(thinking),
        opts.fast,
        fast && model.fast_pending(),
    )
}

impl SessionState {
    /// The caller already resolved this model against the policy and the
    /// provider. Deciding again here is exactly how the app and the agent used
    /// to drift apart, so this adopts what it is handed and stays the only
    /// writer of `session.model`. Drawn, sent and stored then agree for free.
    pub fn from_session(
        open: OpenSession,
        model: &Model,
        _storage: &StateDir,
        defaults: SessionDefaults,
    ) -> Self {
        let OpenSession {
            mut session,
            claim,
            initial_v4,
            preopened_store: _,
        } = open;
        session.set_model(model.spec());
        let catalog_context_window = model.context_window;
        let context_window = session.meta.context_window;
        let model = model
            .capped_context(context_window)
            .unwrap_or_else(|| model.clone());

        let mode = Mode::Build;
        let warnings = Vec::new();

        // Saved model may differ from the live one (updated, removed, etc), so
        // reconcile before anyone reads the toggles or prices history with them.
        let (thinking, pending_thinking, fast, pending_fast) =
            clamp(session.meta.thinking.into(), session.meta.fast, &model);
        let token_usage = session.token_usage;
        let cost = settle_session(&token_usage, session.usage_by_spec_mut(), &model, fast);
        let subsidised_list_cost = session
            .usage_by_spec()
            .values()
            .filter_map(|usage| usage.subsidised_list_cost)
            .reduce(|total, cost| total + cost);
        let context_size = session.meta.context_size;

        let has_durable_history = !session.messages().is_empty() || initial_v4.has_nodes;

        Self {
            thinking,
            pending_thinking,
            defaults,
            thinking_explicit: session.meta.thinking_explicit,
            fast,
            pending_fast,
            workflow: session.meta.workflow,
            active_branch: initial_v4.active_branch,
            active_branch_name: initial_v4.branch_name,
            active_cursor: initial_v4.active_cursor,
            has_durable_history,
            has_compaction_history: initial_v4.has_compaction_history,
            exists_on_disk: initial_v4.exists_on_disk,
            session: Arc::new(session),
            claim,
            model,
            context_window,
            catalog_context_window,
            token_usage,
            cost,
            subsidised_list_cost,
            context_size,
            mode,
            warnings,
        }
    }

    pub fn session_mut(&mut self) -> &mut AppSession {
        Arc::make_mut(&mut self.session)
    }

    /// What the user asked for, whether or not the model can honour it yet.
    /// This is the bit that gets persisted.
    pub fn fast_intent(&self) -> bool {
        self.fast || self.pending_fast
    }

    pub fn thinking_intent(&self) -> ThinkingConfig {
        self.pending_thinking.unwrap_or(self.thinking)
    }

    /// The model's own window, before any session cap.
    pub fn catalog_context_window(&self) -> u32 {
        self.catalog_context_window
    }

    pub fn set_fast(&mut self, fast: bool) {
        (
            self.thinking,
            self.pending_thinking,
            self.fast,
            self.pending_fast,
        ) = clamp(self.thinking_intent(), fast, &self.model);
    }

    pub fn update_model(&mut self, model: &Model) {
        // This also runs on a re-apply with the model the session already has,
        // where discovery is answering, so only a real switch moves the level.
        // A switch resolves the level the way the session opening did, so a
        // model with no entry of its own falls back to what the config asks for
        // instead of keeping the level of the model it came from. A level the
        // user picked stays, and what the old model parked steps aside once
        // something does state a level for the new one.
        //
        // A session saved before `provider.models` has no pick flag, so the
        // fallback is only reached where an entry names a level for one of the
        // two models. Otherwise a switch would move the level for a config that
        // never named a model, which it never did before.
        let entry_names_a_level = maki_config::model_thinking_default(&self.model.spec()).is_some()
            || maki_config::model_thinking_default(&model.spec()).is_some();
        if model.spec() != self.model.spec()
            && !self.thinking_explicit
            && entry_names_a_level
            && let Some(level) = self.defaults.thinking_for(&model.spec())
        {
            self.pending_thinking = None;
            self.thinking = level.into();
        }
        (
            self.thinking,
            self.pending_thinking,
            self.fast,
            self.pending_fast,
        ) = clamp(self.thinking_intent(), self.fast_intent(), model);
        self.session_mut().set_model(model.spec());
        self.catalog_context_window = model.context_window;
        self.model = model
            .capped_context(self.context_window)
            .unwrap_or_else(|| model.clone());
    }

    /// Sets or lifts this session's context window cap. It reaches the model
    /// and the agent on the next `update_model`, which takes the uncapped
    /// model.
    pub fn set_context_window(&mut self, window: Option<u32>) {
        self.context_window = window;
        self.session_mut().set_context_window(window);
    }
}

impl From<Mode> for StoredMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::Build => StoredMode::Build,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{TEST_CONTEXT_WINDOW, test_model, test_pricing};
    use maki_providers::model::FastSupport;
    use maki_providers::{FastPricing, ModelPricing, ThinkingSupport};
    use maki_storage::sessions::{Effort, SessionClaim, SessionError, SessionLog, StoredThinking};
    use test_case::test_case;

    const RECORDED_COST: f64 = 0.42;
    /// What a subsidised turn would have billed; the turn itself billed `$0`.
    const RECORDED_LIST_COST: f64 = 1.75;
    /// A round million, so a per-million rate reads straight off the bill.
    const MILLION_INPUT: TokenUsage = TokenUsage {
        input: 1_000_000,
        output: 0,
        cache_creation: 0,
        cache_read: 0,
        cost: None,
    };
    /// [`MILLION_INPUT`] at `test_pricing`'s standard input rate.
    const LIST_PRICE: f64 = 3.0;
    /// Twice the standard rate, so a resume that ignores `fast` bills half.
    const FAST_INPUT_RATE: f64 = 6.0;
    const UNRESOLVABLE_MODEL: &str = "a-model-no-table-has-ever-heard-of";
    const FAST_FLAG_LOST: &str = "the model has fast pricing, so the flag must survive as stored";
    const THINKING_NOT_LIFTED: &str =
        "a model that requires thinking must not show, or send, thinking off";
    const USAGE_REATTRIBUTED: &str =
        "usage earned under another model must stay keyed to it, not move onto the adopted one";
    const CURSOR_VOIDED_FOR_NOTHING: &str =
        "adopting the model the session already runs on changes no header, so the cursor must live";
    const OLD_SPEC_STAYS_ON_DISK: &str = "the model lives in the header record, which only a rewrite touches, so adopting a new one must void the append cursor";
    const APPEND_FAILED: &str = "append failed for an unrelated reason";
    const A_SWITCH_MOVES_NO_LEVEL_WITHOUT_AN_ENTRY: &str = "a switch must not move the level when no entry names one, or a session saved before provider.models loses what the user set";
    const A_SWITCH_WITHOUT_AN_ENTRY_FOLLS_BACK: &str = "a model with no entry of its own must fall back to the config level, not keep the level of the model it came from";
    const SWITCH_FOLLOWS_THE_ENTRY: &str =
        "a switch follows the entry for the model it moves to, unless the user picked the level";
    const REAPPLY_LEAVES_THE_LEVEL: &str =
        "a re-apply carries the model the session already has, so the level must not move";
    const PARKED_LEVEL_STEPS_ASIDE: &str =
        "a level parked for a model that could not hold it must not answer for the next one";

    fn resumed(session: AppSession, model: &Model) -> SessionState {
        resumed_with(session, model, SessionDefaults::default())
    }

    fn resumed_with(session: AppSession, model: &Model, defaults: SessionDefaults) -> SessionState {
        let tmp = tempfile::tempdir().unwrap();
        let storage = StateDir::from_path(tmp.path().to_path_buf());
        SessionState::from_session(
            OpenSession::claimed(session, &storage),
            model,
            &storage,
            defaults,
        )
    }

    /// Every model resolution reads the installed settings, so a test that
    /// installs one has to put the empty table back.
    struct RestoreModelSettings;

    impl Drop for RestoreModelSettings {
        fn drop(&mut self) {
            maki_config::install_model_settings(None, std::collections::BTreeMap::new());
        }
    }

    fn entry_for(spec: &str, level: Effort) {
        maki_config::install_model_settings(
            None,
            std::collections::BTreeMap::from([(
                spec.to_string(),
                maki_config::ModelDefaults {
                    thinking: Some(StoredThinking::Effort { level }),
                    context_window: None,
                },
            )]),
        );
    }

    /// A model under another id on the same provider, so a switch has a spec to
    /// move to.
    fn model_named(id: &str) -> Model {
        let mut model = test_model();
        model.id = id.into();
        model.thinking_override = Some(ThinkingSupport::Yes);
        model
    }

    /// A model with no entry of its own has to fall back to what the config
    /// asks for, or a switch keeps the level of the model it came from.
    #[test]
    fn a_switch_to_a_model_without_an_entry_falls_back() {
        let _restore = RestoreModelSettings;
        entry_for("anthropic/configured", Effort::High);
        let mut session = AppSession::new("anthropic/configured", "/tmp");
        session.meta.thinking = Some(StoredThinking::Effort {
            level: Effort::High,
        });
        let mut state = resumed_with(
            session,
            &model_named("configured"),
            SessionDefaults {
                thinking: Some(StoredThinking::Effort { level: Effort::Low }),
                ..SessionDefaults::default()
            },
        );
        state.update_model(&model_named("other"));
        assert_eq!(
            state.thinking,
            ThinkingConfig::Effort(Effort::Low),
            "{A_SWITCH_WITHOUT_AN_ENTRY_FOLLS_BACK}"
        );
    }

    /// A switch moves the level only where `provider.models` names one. A
    /// session saved before the table has no pick flag, so without this a
    /// switch would move the level for a config that never named a model.
    #[test]
    fn a_switch_moves_no_level_when_no_entry_names_one() {
        let _restore = RestoreModelSettings;
        maki_config::install_model_settings(None, std::collections::BTreeMap::new());
        let mut session = AppSession::new("anthropic/test-model", "/tmp");
        session.meta.thinking = Some(StoredThinking::Effort {
            level: Effort::High,
        });
        let mut state = resumed_with(
            session,
            &model_named("test-model"),
            SessionDefaults {
                thinking: Some(StoredThinking::Effort { level: Effort::Low }),
                ..SessionDefaults::default()
            },
        );
        state.update_model(&model_named("other"));
        assert_eq!(
            state.thinking,
            ThinkingConfig::Effort(Effort::High),
            "{A_SWITCH_MOVES_NO_LEVEL_WITHOUT_AN_ENTRY}"
        );
    }

    /// A level the config seeded belongs to the model it names, so a switch
    /// follows it. A level the user picked stays where they put it.
    #[test_case(false, true ; "a_seeded_level_follows_the_switch")]
    #[test_case(true, false ; "a_level_the_user_picked_stays")]
    fn a_model_switch_follows_the_config_entry(explicit: bool, follows: bool) {
        let _restore = RestoreModelSettings;
        entry_for("anthropic/target", Effort::High);
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.thinking = Some(StoredThinking::Off);
        session.meta.thinking_explicit = explicit;
        let mut state = resumed(session, &model_named("test-model"));
        state.update_model(&model_named("target"));
        assert_eq!(
            state.thinking,
            if follows {
                ThinkingConfig::Effort(Effort::High)
            } else {
                ThinkingConfig::Off
            },
            "{SWITCH_FOLLOWS_THE_ENTRY}"
        );
    }

    /// A re-apply carries the model the session already has, which is what
    /// discovery answering looks like, so the level must not move.
    #[test]
    fn a_reapply_with_the_same_model_leaves_the_level_alone() {
        let _restore = RestoreModelSettings;
        entry_for("anthropic/test-model", Effort::High);
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.thinking = Some(StoredThinking::Off);
        let mut state = resumed(session, &model_named("test-model"));
        state.update_model(&model_named("test-model"));
        assert_eq!(
            state.thinking,
            ThinkingConfig::Off,
            "{REAPPLY_LEAVES_THE_LEVEL}"
        );
    }

    /// What the old model parked was held back because it could not hold it, so
    /// an entry for the model it moves to beats it.
    #[test]
    fn an_entry_beats_the_level_parked_for_the_old_model() {
        let _restore = RestoreModelSettings;
        entry_for("anthropic/target", Effort::Medium);
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.thinking = Some(StoredThinking::Effort {
            level: Effort::High,
        });
        let mut blind = test_model();
        blind.thinking_override = Some(ThinkingSupport::No);
        let mut state = resumed(session, &blind);
        assert_eq!(
            state.pending_thinking,
            Some(ThinkingConfig::Effort(Effort::High)),
            "{PARKED_LEVEL_STEPS_ASIDE}"
        );
        state.update_model(&model_named("target"));
        assert_eq!(
            state.thinking,
            ThinkingConfig::Effort(Effort::Medium),
            "{PARKED_LEVEL_STEPS_ASIDE}"
        );
    }

    /// An old session: counters, no per-model breakdown.
    fn session_with_counters() -> AppSession {
        let mut session = AppSession::new("test-model", "/tmp");
        session.token_usage = MILLION_INPUT;
        session
    }

    fn build_session() -> AppSession {
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.mode = Some(StoredMode::Build);
        session
    }

    /// A resumed session opens on the bill it ran up, not on its counters
    /// re-priced with whatever model is selected now. The model that recorded
    /// this one prices to nothing, so only the recorded cost can answer.
    #[test]
    fn resumed_session_opens_on_the_cost_its_turns_recorded() {
        let mut session = session_with_counters();
        session.add_model_usage(
            UNRESOLVABLE_MODEL,
            "anthropic",
            session.token_usage.billed(Some(RECORDED_COST)),
        );
        let state = resumed(session, &test_model());
        assert_eq!(state.cost, Some(RECORDED_COST));
    }

    /// The list price is written per model and never re-derived, so a resumed
    /// subsidised session has to add the stored rows back up. Dropping it left
    /// the status bar on a bare `$0.000` until the next turn landed.
    #[test]
    fn resumed_session_restores_the_recorded_list_price() {
        let mut session = session_with_counters();
        session.add_model_usage(
            UNRESOLVABLE_MODEL,
            "anthropic",
            session
                .token_usage
                .billed_with_subsidised_list_cost(Some(0.0), Some(RECORDED_LIST_COST)),
        );
        let state = resumed(session, &test_model());
        assert_eq!(state.subsidised_list_cost, Some(RECORDED_LIST_COST));
    }

    /// Nothing subsidised ever ran, so there is no reference figure to show
    /// and the status bar must not invent one.
    #[test]
    fn resumed_metered_session_has_no_list_price() {
        let mut session = session_with_counters();
        session.add_model_usage(
            UNRESOLVABLE_MODEL,
            "anthropic",
            session.token_usage.billed(Some(RECORDED_COST)),
        );
        assert_eq!(resumed(session, &test_model()).subsidised_list_cost, None);
    }

    /// Older sessions kept counters only, and those are priced with the
    /// session's own clamped `fast` flag. A hardcoded `false` would open a
    /// resumed fast session on half its bill.
    #[test_case(false => Some(LIST_PRICE)     ; "standard_rates")]
    #[test_case(true  => Some(FAST_INPUT_RATE) ; "fast_rates")]
    fn resume_without_a_breakdown_prices_the_counters(fast: bool) -> Option<f64> {
        let mut session = session_with_counters();
        session.meta.fast = fast;
        let model = Model {
            pricing: ModelPricing {
                fast: Some(FastPricing {
                    input: FAST_INPUT_RATE,
                    output: test_pricing().output,
                }),
                ..test_pricing()
            },
            ..test_model()
        };

        let state = resumed(session, &model);

        assert_eq!(state.fast, fast, "{FAST_FLAG_LOST}");
        state.cost
    }

    #[test_case(FastSupport::Pending, false, true ; "pending_preserves_saved_intent")]
    #[test_case(FastSupport::Supported, true, false ; "supported_restores_fast")]
    #[test_case(FastSupport::Unsupported, false, false ; "unsupported_clears_saved_intent")]
    fn resume_fast_support(support: FastSupport, fast: bool, pending: bool) {
        let mut session = session_with_counters();
        session.meta.fast = true;
        let mut model = test_model();
        model.supports_fast_override = Some(support);
        model.pricing.fast = Some(FastPricing {
            input: FAST_INPUT_RATE,
            output: test_pricing().output,
        });
        let state = resumed(session, &model);
        assert_eq!((state.fast, state.pending_fast), (fast, pending));
        assert_eq!(
            state.cost,
            Some(if fast { FAST_INPUT_RATE } else { LIST_PRICE })
        );
    }

    #[test_case(FastSupport::Supported, false, true, false ; "discovery_enables_fast")]
    #[test_case(FastSupport::Unsupported, false, false, false ; "discovery_rejects_fast")]
    #[test_case(FastSupport::Pending, false, false, true ; "still_pending_keeps_intent")]
    #[test_case(FastSupport::Supported, true, true, false ; "switch_keeps_pending_intent")]
    fn pending_fast_model_update(support: FastSupport, switch: bool, fast: bool, pending: bool) {
        let mut session = session_with_counters();
        session.meta.fast = true;
        let mut model = test_model();
        model.supports_fast_override = Some(FastSupport::Pending);
        let mut state = resumed(session, &model);
        assert_eq!((state.fast, state.pending_fast), (false, true));
        if switch {
            model.id = UNRESOLVABLE_MODEL.into();
        }
        model.supports_fast_override = Some(support);
        state.update_model(&model);
        assert_eq!((state.fast, state.pending_fast), (fast, pending));
    }

    #[test]
    fn from_session_adopts_the_model_it_is_given() {
        let tmp = tempfile::tempdir().unwrap();
        let storage = StateDir::from_path(tmp.path().to_path_buf());
        let resolved = test_model();
        let mut session = build_session();
        session.model = "openai/gpt-5".into();

        let state = SessionState::from_session(
            OpenSession::claimed(session, &storage),
            &resolved,
            &storage,
            SessionDefaults::default(),
        );

        assert_eq!(state.model.spec(), resolved.spec());
        assert_eq!(state.session.model, resolved.spec());
    }

    #[test]
    fn build_mode_is_restored() {
        let tmp = tempfile::tempdir().unwrap();
        let storage = StateDir::from_path(tmp.path().to_path_buf());
        let session = build_session();
        let state = SessionState::from_session(
            OpenSession::claimed(session, &storage),
            &test_model(),
            &storage,
            SessionDefaults::default(),
        );
        assert_eq!(state.mode, Mode::Build);
    }

    /// The level `clamped` picks is its own business. All this layer promises
    /// is that it asks, instead of keeping its own rule that only knew how to
    /// turn thinking off.
    #[test]
    fn update_model_lifts_thinking_for_a_model_that_requires_it() {
        let mut state = resumed(AppSession::new("test-model", "/tmp"), &test_model());
        state.thinking = ThinkingConfig::Off;

        let mut required = test_model();
        required.thinking_override = Some(ThinkingSupport::Required);
        state.update_model(&required);

        assert_ne!(state.thinking, ThinkingConfig::Off, "{THINKING_NOT_LIFTED}");
    }

    const CAP: u32 = 50_000;
    const SMALL_WINDOW: u32 = 30_000;

    /// The stored cap holds on resume and across model switches, never raises
    /// a smaller model's window, and lifting it brings the model's own back.
    #[test]
    fn context_window_cap_follows_the_session_across_models() {
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.context_window = Some(CAP);
        let mut state = resumed(session, &test_model());
        assert_eq!(state.model.context_window, CAP);
        assert_eq!(state.catalog_context_window(), TEST_CONTEXT_WINDOW);

        let mut small = test_model();
        small.context_window = SMALL_WINDOW;
        state.update_model(&small);
        assert_eq!(state.model.context_window, SMALL_WINDOW);

        state.update_model(&test_model());
        assert_eq!(state.model.context_window, CAP);

        state.set_context_window(None);
        state.update_model(&test_model());
        assert_eq!(state.model.context_window, TEST_CONTEXT_WINDOW);
        assert_eq!(state.session.meta.context_window, None);
    }

    /// Resume no longer re-derives the model, so the stored toggle now meets
    /// whatever the caller resolved with no `adjust_model` behind it to paper
    /// over a mismatch. A model that cannot think has to silence the toggle,
    /// one that can has to keep it.
    #[test_case(StoredThinking::Adaptive, ThinkingSupport::No => ThinkingConfig::Off ; "unsupported_silences_adaptive")]
    #[test_case(StoredThinking::Effort { level: Effort::High }, ThinkingSupport::No => ThinkingConfig::Off ; "unsupported_silences_effort")]
    #[test_case(StoredThinking::Adaptive, ThinkingSupport::Yes => ThinkingConfig::Adaptive ; "supported_preserves_adaptive")]
    #[test_case(StoredThinking::Effort { level: Effort::High }, ThinkingSupport::Yes => ThinkingConfig::Effort(Effort::High) ; "supported_preserves_effort")]
    #[test_case(StoredThinking::Budget { tokens: 4096 }, ThinkingSupport::Yes => ThinkingConfig::Budget(4096) ; "supported_preserves_budget")]
    fn resume_clamps_stored_thinking_to_the_adopted_model(
        stored: StoredThinking,
        support: ThinkingSupport,
    ) -> ThinkingConfig {
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.thinking = Some(stored);
        let model = Model {
            thinking_override: Some(support),
            ..test_model()
        };

        resumed(session, &model).thinking
    }

    #[test_case(StoredThinking::Off)]
    #[test_case(StoredThinking::Adaptive)]
    #[test_case(StoredThinking::Effort { level: Effort::High })]
    #[test_case(StoredThinking::Budget { tokens: 8192 })]
    fn discovery_restores_thinking_after_startup_clamps_it(stored: StoredThinking) {
        let mut session = AppSession::new("test-model", "/tmp");
        session.meta.thinking = Some(stored);
        let mut model = test_model();
        model.thinking_override = Some(ThinkingSupport::No);
        let mut state = resumed(session, &model);
        assert_eq!(state.thinking, ThinkingConfig::Off);

        state.set_fast(false);
        model.thinking_override = Some(ThinkingSupport::Yes);
        state.update_model(&model);

        assert_eq!(state.thinking, ThinkingConfig::from(stored));
    }

    /// Adoption overwrites `session.model`, so the per-model breakdown is the
    /// only record left of who earned what. Resuming onto a different model
    /// leaves that history where it stands instead of re-keying it.
    #[test]
    fn adopting_a_model_leaves_recorded_usage_with_the_model_that_earned_it() {
        let mut session = session_with_counters();
        session.add_model_usage(
            UNRESOLVABLE_MODEL,
            "anthropic",
            session.token_usage.billed(Some(RECORDED_COST)),
        );

        let state = resumed(session, &test_model());

        let by_model = state.session.usage_by_spec();
        assert!(
            by_model.len() == 1
                && by_model.contains_key(&format!("anthropic/{UNRESOLVABLE_MODEL}")),
            "{USAGE_REATTRIBUTED}"
        );
    }

    /// The writer only starts the file over when the log reports divergence, so
    /// a quiet `set_model` would leave the old spec in the header and the next
    /// `maki` would resume on it. The other direction costs as well, since
    /// voiding the cursor for an unchanged spec buys a rewrite on every resume.
    #[test_case(false ; "same_model_keeps_the_append_cursor")]
    #[test_case(true ; "new_model_voids_the_append_cursor")]
    fn adopting_a_model_rewrites_the_header_only_when_the_spec_moves(adopt_other: bool) {
        let tmp = tempfile::tempdir().unwrap();
        let storage = StateDir::from_path(tmp.path().to_path_buf());
        let mut model = test_model();
        let session = AppSession::new(&model.spec(), "/tmp");
        let claim = SessionClaim::acquire_in(session.id, tmp.path()).unwrap();
        let mut log = SessionLog::rewrite(tmp.path(), &claim, &session).unwrap();
        if adopt_other {
            model.id = UNRESOLVABLE_MODEL.into();
        }

        let state = SessionState::from_session(
            OpenSession {
                session,
                claim: claim.clone(),
                initial_v4: crate::InitialV4Meta::fresh(),
                preopened_store: None,
            },
            &model,
            &storage,
            SessionDefaults::default(),
        );

        match log.append(&claim, &state.session) {
            Ok(()) => assert!(!adopt_other, "{OLD_SPEC_STAYS_ON_DISK}"),
            Err(SessionError::LogDiverged { .. }) => {
                assert!(adopt_other, "{CURSOR_VOIDED_FOR_NOTHING}")
            }
            Err(e) => panic!("{APPEND_FAILED}: {e}"),
        }
    }
}

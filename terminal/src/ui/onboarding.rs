use ratatui::layout::Rect;

pub(crate) const ONBOARDING_TITLE: &str = "  ForeRSI";
pub(crate) const ONBOARDING_SUBTITLE: &str = "  Agent team workspace";
pub(crate) const ONBOARDING_DESCRIPTION: [&str; 3] = [
    "  Open Work progress to see explorations and results.",
    "  Select an agent in the sidebar to open its conversation.",
    "  Drag pane borders to resize, or right-click for options.",
];
pub(crate) const ONBOARDING_PREFIX_SUFFIX: &str = " enters prefix mode · ";
pub(crate) const ONBOARDING_HELP_LABEL: &str = "?";
pub(crate) const ONBOARDING_HELP_SUFFIX: &str = " shows keybinds and settings";
pub(crate) const ONBOARDING_NEXT: &str = "  next: review optional agent integrations";

pub(crate) fn onboarding_welcome_continue_rect(area: Rect) -> Rect {
    super::widgets::continue_button_rect(area)
}

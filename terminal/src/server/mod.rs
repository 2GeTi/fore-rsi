mod alt_screen_read;
pub mod autodetect;
pub(crate) mod client_io;
pub(crate) mod clipboard_image;
#[cfg(unix)]
pub(crate) mod handoff;
pub mod headless;
pub(crate) mod keybindings;
pub(crate) mod notifications;
pub(crate) mod pane_input;
#[cfg(test)]
mod render_scale_benchmark;
pub(crate) mod render_stream;
pub(crate) mod shutdown;
pub mod socket_paths;

//! Wire protocol for ForeRSI terminal server/client communication.
//!
//! Organizes the binary protocol into orthogonal single-owner modules:
//! - [`framing`]: length-prefixed bincode framing, shared sizing helpers, and version negotiation
//! - [`client`]: client-to-server messages, semantic input events, and host theme updates
//! - [`frame`]: wire cell/cursor/frame representation and packed color/modifier codecs
//! - [`surface`]: pane surface geometry, incremental patches, popups, and Kitty graphics scenes
//! - [`server`]: client-shell projection snapshots, notifications, and server-to-client messages
//!
//! `PROTOCOL_VERSION` guards same-install direct-terminal and internal
//! operations. Client-owned shells negotiate the independent stable endpoint
//! contract in [`super::endpoint`].

mod client;
mod frame;
mod framing;
mod server;
mod surface;

#[cfg(test)]
mod tests;

/// Current protocol version. Bumped when wire format changes incompatibly.
pub const PROTOCOL_VERSION: u32 = 22;

/// Maximum allowed frame payload size (2 MB). Frames larger than this are
/// rejected to prevent denial-of-service via oversized length prefixes.
pub const MAX_FRAME_SIZE: usize = 2 * 1024 * 1024;

/// Maximum allowed server-to-client frame payload when Kitty graphics are enabled.
/// Normal traffic keeps `MAX_FRAME_SIZE`; this larger cap is only for explicit
/// image payloads that are naturally much larger after base64 encoding.
pub const MAX_GRAPHICS_FRAME_SIZE: usize = 32 * 1024 * 1024;

/// Maximum clipboard image payload size for remote paste bridging.
pub const MAX_CLIPBOARD_IMAGE_PAYLOAD: usize = 16 * 1024 * 1024;

#[cfg(test)]
pub use client::ClientHostColor;
pub use client::{
    AttachScrollDirection, AttachScrollSource, ClientClipboardImageTarget, ClientHostAppearance,
    ClientHostDefaultColorKind, ClientHostThemeUpdate, ClientKeyCode, ClientKeyKind, ClientMessage,
    ClientMouseButton, ClientMouseGeometry, ClientMouseKind, ClientMousePosition,
    ClientPaneInputEvent, ClientSurfaceSize, RenderEncoding,
};
#[cfg(any(windows, test))]
pub use client::{ClientInputEvent, ClientKeySource};
pub(crate) use frame::{
    color_to_u32, modifier_to_u16, modifier_with_underline_style, underline_style_from_modifier,
};
pub use frame::{CellData, CursorState, FrameData};
pub(crate) use framing::encoded_bincode_size;
pub use framing::{check_client_version, read_message, write_message, FramingError, VersionCheck};
pub use server::{
    ClientShellAgent, ClientShellCommand, ClientShellCommandAction, ClientShellPane,
    ClientShellSnapshot, ClientShellTab, ClientShellTabStatusSegment, ClientShellWorkspace,
    ClientShellWorktree, NotifyKind, SemanticNotification, SemanticNotificationKind,
    SemanticNotificationSound, ServerMessage, TerminalFrame,
};
pub use surface::{
    ClientShellPopupSize, ClientShellPopupSurface, PaneSurfaceFrame, PaneSurfacePane,
    PaneSurfacePatch, PaneSurfacePatchRow, PaneSurfaceScrollMetrics, PaneSurfaceSplit,
    PaneSurfaceSplitDirection, SurfaceGraphicsAsset, SurfaceGraphicsAssetKey,
    SurfaceGraphicsFormat, SurfaceGraphicsPlacement, SurfaceGraphicsScene, SurfaceGraphicsSource,
    SurfaceGraphicsTarget, SurfaceRect,
};

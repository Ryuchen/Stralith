use gpui_kit::{Pixels, px};
// Logical pixels. A single scale keeps dense monitoring views and
// full-width configuration pages aligned at every Windows DPI setting.
const UNIT: f32 = 4.;
pub const LABEL: Pixels = px(UNIT);
pub const INLINE: Pixels = px(2. * UNIT);
pub const GROUP: Pixels = px(3. * UNIT);
pub const CARD: Pixels = px(4. * UNIT);
pub const SECTION: Pixels = px(5. * UNIT);
pub const PAGE: Pixels = px(6. * UNIT);

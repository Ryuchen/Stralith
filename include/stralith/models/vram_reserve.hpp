// include/stralith/models/vram_reserve.hpp - every model's default `--vram-reserve-mib`, in one place.
//
// The reserve is the VRAM the main card leaves free. A model that leaves its late allocations (graphs, scratch, a
// window's buffers) out of its own memory plan covers them here; each entry says what its value is for. A value given
// on the command line replaces the default (program/flag_rules.hpp, resolve_vram_reserve), and a floor a model needs
// (the platform's) raises either one. The `docs` text is the entry's wording in the
// `vram-reserve-mib` row of docs/configuration/index.md; tests/models/vram_reserve_test.cpp keeps the two equal.
#pragma once

namespace stralith::models {

struct VramReserveDefault {
    const char* arch;        ///< the model's architecture name
    int mib;                 ///< the default on one card
    int split_card_mib;      ///< the default a card takes when the model runs over several cards
    const char* covers;      ///< what the reserve is for on this model
    const char* docs;        ///< the entry's text in the docs row (empty: the default is 0 and the row does not list it)
};

/// The default a start with `cards` cards takes.
constexpr int default_vram_reserve_mib(const VramReserveDefault& d, int cards) { return cards > 1 ? d.split_card_mib : d.mib; }

inline constexpr VramReserveDefault kQwen4expReserve = {
    "qwen4exp", 700, 700,
    "the graphs, the hit scratch and the head, which the expert cache auto-size leaves out of its plan",
    "700 on Flash-Next, which lowers it to 300 on a card with too few slots"};

/// Qwen4-35B-A3B's shape (kA3bShape) on a driver that fails an allocation past the end of the card.
inline constexpr VramReserveDefault kQwen4A3bReserve = {
    "qwen4exp-a3b", 544, 544,
    "the graphs, the hit scratch and the head beside an expert cache that already counts what loads after it, where a "
    "full card fails an allocation; a driver that pages device memory keeps qwen4exp's",
    "544 on Qwen4-35B-A3B (700 on Windows and WSL2, which page device memory), also lowered to 300 on a card with too few slots"};

inline constexpr VramReserveDefault kMuseglimmerReserve = {
    "museglimmer", 1024, 1024,
    "the card's spare: the graphs and scratch allocated after the plan, and the vision modules' load",
    "1 GiB on Muse Glimmer 1.5"};

/// The reserve an unset value shrinks to on a card the default leaves too few expert slots (qwen4exp).
inline constexpr int kQwen4expSmallCardReserveMib = 300;

/// Every entry, in the order the docs row lists them.
inline constexpr const VramReserveDefault* kVramReserveDefaults[] = {
    &kQwen4expReserve, &kQwen4A3bReserve, &kMuseglimmerReserve};

}  // namespace stralith::models

#pragma once

#include <string_view>

namespace pricer {

// Returns the current build version string of the pricing engine.
[[nodiscard]] std::string_view version() noexcept;

} // namespace pricer
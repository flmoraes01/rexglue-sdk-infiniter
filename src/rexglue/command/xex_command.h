/**
 * @file        rexglue/command/xex_command.h
 * @brief       Reads resources out of an XEX
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include "../cli_context.h"

namespace CLI {
class App;
}

namespace rexglue::cli {

/**
 * Registers the xex commands. `xex icon` writes the title's icon (the PNG of its XDBF resource),
 * so a title project can give its executable the game's icon from the user's own XEX.
 *
 * @param pending Receives the action when the command is chosen.
 */
void RegisterXEX(CLI::App& parent, const CLIContext& ctx, DeferredAction& pending);

}  // namespace rexglue::cli

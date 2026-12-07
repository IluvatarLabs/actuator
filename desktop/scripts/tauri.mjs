// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Runs the Tauri CLI. For `build`, Rust writes the build machine's home, checkout and Cargo
// folders into the app as `~`, `/actuator` and `/cargo`, so a release holds no path or account
// name from the machine that built it (rustc's --remap-path-prefix; Cargo's `trim-paths` is not
// stable).
import { spawnSync } from "node:child_process";
import { homedir } from "node:os";
import { join, resolve } from "node:path";

const args = process.argv.slice(2);
const env = { ...process.env };
if (args[0] === "build") {
  const home = homedir();
  const cargoHome = process.env.CARGO_HOME || join(home, ".cargo");
  const checkout = resolve(process.cwd(), "..");
  // The last matching prefix wins, so the more specific ones come last.
  const remaps = [
    `--remap-path-prefix=${home}=~`,
    `--remap-path-prefix=${checkout}=/actuator`,
    `--remap-path-prefix=${cargoHome}=/cargo`,
  ];
  const existing = env.CARGO_ENCODED_RUSTFLAGS
    ? env.CARGO_ENCODED_RUSTFLAGS.split("\x1f")
    : (env.RUSTFLAGS || "").split(/\s+/).filter(Boolean);
  env.CARGO_ENCODED_RUSTFLAGS = [...existing, ...remaps].join("\x1f");
  delete env.RUSTFLAGS;
}
const result = spawnSync("tauri", args, { stdio: "inherit", env, shell: process.platform === "win32" });
process.exit(result.status ?? 1);

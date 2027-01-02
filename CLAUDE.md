# CLAUDE.md

## Dependencies on the sibling repositories

This repository depends on the sibling repositories `del-geo`, `del-msh`, `del-canvas`, `del-dlpack`, `del-cudarc` and `del-objc2-metal`,
which are checked out next to this one. Each `Cargo.toml` has two alternative blocks for them:

- `# for develop`: local path (e.g., `del-geo-core = {path = "../del-geo/del-geo-core" }`)
- `# for push` / `# for GitHub push`: online git repository (e.g., `del-geo-core = { git = "https://github.com/nobuyuki83/del-geo.git"}`)

Exactly one of the two is active, and the other is commented out.
The local path may be used while developing, but **it must never be committed**, because it does not exist on GitHub and the CI.

| File | Dependencies to switch |
| --- | --- |
| `Cargo.toml` | `del-geo-core`, `del-msh-cpu`, `del-canvas`, `del-dlpack`, `del-objc2-metal` |
| `del-splat-cuda/Cargo.toml` | `del-cudarc`, `del-geo-core`, `del-msh-cpu`, `del-canvas`, `del-geo-cpp-headers` |

Paths inside this repository (`del-splat-cpu`, `del-splat-cuda`) stay as they are.

`del-splat-cuda` always needs CUDA, so it is outside the workspace. `--workspace` does not include its tests and examples.
Use `--manifest-path del-splat-cuda/Cargo.toml` for them. Its own `Cargo.lock` is not tracked.

## Committing changes

When asked to commit, follow these steps in order:

1. For each sibling repository that is used by a local path, check that its local state is online:
   `git -C ../<repo> fetch`, then `git -C ../<repo> status -sb` should show no changes and no `ahead`.
   - If there are uncommitted or unpushed changes, abort and ask the user to push that repository first.
     Do not commit or push the sibling repository by yourself.
2. Switch the dependencies from the local path to the online git repository:
   comment out the lines under `# for develop`, and uncomment the lines under `# for push`.
   Keep the options such as `optional = true`. Do not add `features = ["cuda"]` in the root `Cargo.toml`,
   because the CI does not have CUDA. The `cuda` feature of `del-splat-dlpack` enables it.
3. Check that no local path to the outside of this repository remains. Run in Git Bash at the root of the repository:

   ```bash
   grep -nE '^[^#]*path *= *"(\.\./|/|[A-Za-z]:)' Cargo.toml
   grep -nE '^[^#]*path *= *"(\.\./\.\./|/|[A-Za-z]:)' del-splat-*/Cargo.toml
   ```

   - **If either command prints anything, abort the commit** and report the lines to the user.
4. Run `cargo update` and `cargo update --manifest-path del-splat-cuda/Cargo.toml` to use the latest commits of the online repositories.
   The root `Cargo.lock` is tracked, so commit it together. It fixes the commits of all the dependencies, and the CI uses the same ones.
   - Do this after the step 2. While the local paths are used, `Cargo.lock` does not have the commits of the sibling repositories.
     `grep -A2 -E '^name = "del-(geo|msh|canvas|dlpack|cudarc|objc2-metal)' Cargo.lock` should show a `source` line for every package.
     If not, abort.
5. Run `cargo fmt --all`, which the CI also checks. Do this after the step 2, because it also formats the sibling repositories used by a local path.
   Then run `cargo tree --workspace -i cudarc`. It should fail with "did not match any packages". Otherwise the CI fails without CUDA, so abort.
6. Run `cargo clippy --workspace --all-targets --features del-splat-dlpack/cuda -- -D warnings`
   and `cargo clippy --manifest-path del-splat-cuda/Cargo.toml --all-targets -- -D warnings`.
   - If it reports warnings or errors, abort and ask the user whether to fix them automatically.
7. Run `cargo test --workspace --features del-splat-dlpack/cuda`
   and `cargo test --manifest-path del-splat-cuda/Cargo.toml`.
   - If it fails, abort. If the online version does not have an API that the local version has, tell the user which repository to push.
   - On a machine without CUDA, omit `--features ...` and the commands for `del-splat-cuda` in the steps 4, 6 and 7, and tell the user that the CUDA code was not checked.
8. Stage all changes, including new and deleted files, with `git add -A`.
9. Commit with a message that summarizes the changes:
   - First line: a concise summary of about 50 characters, in English, imperative mood
     (e.g. "Add spherical harmonics color").
   - If needed, add a blank line followed by bullet points explaining what changed and why.

When aborting, do not commit, and tell the user which step failed and why.
After the commit, leave the dependencies online. Switch back to the local path only when the user needs to edit a sibling repository.

## Pushing changes

**Do not push unless the user explicitly says "push".**

When asked to push:

1. If there are uncommitted changes, first execute the procedure in "Committing changes".
2. Check that the commits to push have no local path. Run the check in the step 3 of "Committing changes" again, and abort if it prints anything.
3. Run `git push`.

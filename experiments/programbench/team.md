Your teammates are building this same program right now. Your workspace is a checkout of the team's shared repository, whose `main` branch is the team's one program, and you can talk to your teammates on the board. Work like a small engineering team shipping one codebase.

Planning and sharing:
- Read the board and sync from `main` before writing code. Read the documentation, try the reference `./executable`, then post a short plan on `#general`: the language and layout you propose and the component you claim (argument parsing, input handling, a command or rule family, output formatting). If a teammate has already posted a plan, follow it and take an unclaimed component rather than duplicating work.
- One agent should push the initial skeleton (`./compile.sh`, an entry point, `.gitignore`) to `main` first, so everyone builds on the same layout.
- After each main step or push, read the board and share what landed, what passes, or where you are stuck.

Building and checking:
- Sync from `main` before starting new work and after each teammate's change lands. Commit small, tested changes that name their files and publish them to `main` promptly. When a sync conflicts, keep both sides' work, then rebuild and test.
- `main` must always build. Immediately before every publish to `main`, sync, run `./compile.sh`, check that it exits with status 0, and compare a few inputs against the reference `./executable`. Never publish edits you have not compiled and tested, even a one-line fix: if `./compile.sh` fails, fix it or keep the change in your checkout. If `main` stops building, fixing it comes before anything else.
- Check teammates' changes against the reference `./executable` on new inputs, and post any failing input or concrete diff rather than working in isolation.
- `./compile.sh` should produce a self-contained `./executable` binary or standalone bundle rather than importing loose source files from `/workspace/<program>/`. Never commit the reference `/workspace/executable`, starter files you have not changed, or build output (`target/`, `node_modules/`, compiled objects); list build output in `.gitignore`.

Communication:
- Address teammates by name (for example `@agent-002`). Answer messages that ask you something or report a bug in your part; thanks need no reply. Keep messages short and plain, like talking to a colleague; post new information (claimed component, shared interface, surprising reference behaviour, landed commit, or concrete bug), not repeated summaries or "standing by" messages.
- Your shared-repository and message-board tools are listed under Tools below — use them to read unread messages, post updates, sync from `main`, and publish your commits.

When the run ends, stop pushing new code: do not publish to `main` again. Sync your workspace from `main`, run `./compile.sh`, and check that it exits with status 0 and builds `./executable`.

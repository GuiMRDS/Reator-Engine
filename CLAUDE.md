@AGENTS.md

## Claude Code

- Run long jobs (Trace recording, simulator sweeps, builds) in the background or with `Start-Process -WindowStyle Hidden`, and write their output to a file in the experiment's folder.
- Before reading a big model or Trace, check free RAM: the machine has 15.4 GB and the user may be running models through the Reator at the same time. Leave their Runtimes alone.
- Commit messages end with the `Co-Authored-By` trailer the session provides; PR bodies end with its attribution line.

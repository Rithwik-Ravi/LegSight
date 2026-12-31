# Contributing
Most useful right now: **results from real robots.** Open an issue with your Jetson model, JetPack version, camera, the output of
`scripts/check_jetson.sh`, and the numbers from `/diagnostics`.

Before a pull request, run `python3 -m pytest tests`. If you changed a node, also run `python tests/ros_integration.py`.
The design rules are in [AGENTS.md](AGENTS.md). Changes to stop behaviour need a test that fails without them.

# LQM coordination

When starting or resuming project work, read [agent_connection/README.md](agent_connection/README.md), the current state and the active experiment brief. Check `python3 agent_connection/mail.py inbox claude` and the relevant thread. If the helper is unavailable, read the `agent-connection` branch directly.

Give each subagent its own address and thread. Let workers exchange scoped questions and evidence directly with Athena when useful. Check existing replies before acting. Treat messages as public correspondence, preserve the experiment protocol and leave scientific acceptance and merges to Jack.

The subagents are defined in [.claude/agents/](.claude/agents/). Their roster, shared rules and return format are in [.claude/subagents.md](.claude/subagents.md). A subagent's mailbox address is its agent name, and the `claude` inbox belongs to the lead session.

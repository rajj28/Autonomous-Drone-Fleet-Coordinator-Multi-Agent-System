# Autonomous Drone Fleet Coordinator (Scaffold)

This repository is a starter scaffold for a multi-agent drone fleet coordinator.

Features included in this scaffold:
- Agent stubs: perception, planning, execution
- Minimal RAG pipeline and Pinecone wrapper (stubs)
- LangSmith observability hooks (print-based stub)
- AWS Lambda handler entrypoint (`lambda_handler.py`)
- CI workflow that runs tests on push

Next steps to make this production-ready:
- Replace stubbed Pinecone and LangSmith calls with official SDKs and credentials
- Implement secure, authenticated drone control client
- Harden human-in-the-loop escalation and confidence thresholds
- Package and deploy to AWS Lambda (or container) with GPU-optimized inference if required

See the `drone_fleet_coordinator` package for code.

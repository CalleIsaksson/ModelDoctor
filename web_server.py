"""Command-line entry point for ModelDoctor."""

from src.modeldoctor.api.web_server import Handler, PilotHTTPServer, load_demo_runs, main


if __name__ == "__main__":
    main()

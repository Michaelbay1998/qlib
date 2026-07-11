#!/usr/bin/env python
"""
Qlib Assistant Skill Implementation
Provides functionality for common Qlib operations
"""
import argparse
import sys
import os
import json

def install_qlib_if_missing():
    """Check and install Qlib if not already installed"""
    try:
        import qlib
        return True
    except ImportError:
        print("Qlib is not installed. Attempting to install...")
        try:
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pyqlib"])
            import qlib
            print("✓ Qlib successfully installed!")
            return True
        except Exception as e:
            print(f"✗ Failed to install Qlib: {e}")
            return False

def init_qlib(provider_uri, region):
    """Initialize the Qlib environment"""
    if not install_qlib_if_missing():
        print("Cannot initialize Qlib as installation failed.")
        return

    try:
        import qlib
        qlib.init(provider_uri=provider_uri, region=region)
        print(f"✓ Qlib initialized successfully with provider_uri='{provider_uri}', region='{region}'")
    except Exception as e:
        print(f"✗ Error initializing Qlib: {e}")

def get_data(market, start_date, end_date):
    """Get financial data from Qlib"""
    if not install_qlib_if_missing():
        print("Cannot get data as Qlib is not available.")
        return

    try:
        from qlib.data import D
        instruments = D.instruments(market)
        print(f"✓ Retrieved {len(instruments)} instruments from {market}")

        # Just show first 5 instruments as example
        print(f"Sample instruments: {instruments[:5]}")
    except Exception as e:
        print(f"✗ Error getting data: {e}")

def start_experiment(exp_name):
    """Start a Qlib experiment"""
    if not install_qlib_if_missing():
        print("Cannot start experiment as Qlib is not available.")
        return

    try:
        from qlib.workflow import R
        # Start a new experiment context
        with R.start(experiment_name=exp_name):
            print(f"✓ Started experiment: {exp_name}")
            # Here we would normally do model training and evaluation
    except Exception as e:
        print(f"✗ Error starting experiment: {e}")

def main():
    parser = argparse.ArgumentParser(description="Qlib Assistant Skill")
    parser.add_argument("command", help="Command to execute: init, get_data, start_exp")
    parser.add_argument("--provider-uri", help="Provider URI for initialization")
    parser.add_argument("--region", help="Region for initialization")
    parser.add_argument("--market", help="Market identifier for data retrieval")
    parser.add_argument("--start-date", help="Start date for data retrieval")
    parser.add_argument("--end-date", help="End date for data retrieval")
    parser.add_argument("--name", help="Experiment name")

    args = parser.parse_args()

    if args.command == "init":
        if not args.provider_uri or not args.region:
            print("Error: --provider-uri and --region are required for init command")
            sys.exit(1)
        init_qlib(args.provider_uri, args.region)
    elif args.command == "get_data":
        if not args.market or not args.start_date or not args.end_date:
            print("Error: --market, --start-date, and --end-date are required for get_data command")
            sys.exit(1)
        get_data(args.market, args.start_date, args.end_date)
    elif args.command == "start_exp":
        if not args.name:
            print("Error: --name is required for start_exp command")
            sys.exit(1)
        start_experiment(args.name)
    else:
        print(f"Unknown command: {args.command}")
        print("Available commands: init, get_data, start_exp")
        sys.exit(1)

if __name__ == "__main__":
    main()
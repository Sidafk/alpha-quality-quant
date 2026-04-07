#!/usr/bin/env python3
import os
import sys
import time
from tabulate import tabulate
from pyfiglet import Figlet

# Add src and monitoring to path for easy imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'monitoring'))

import import_csv_universe
import update_universe
import scanner_v1_legacy
import scanner_v2
import scanner_v3
import scanner_v4
import scanner_v5
import scanner_v6
import scanner_v8_final
import manager
import track_performance
import health_monitor

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    clear_screen()
    f = Figlet(font='slant')
    print(f.renderText('QUANT  OS'))
    print("="*60)
    print(" MIDCAP ALPHA QUALITY STRATEGY - THE GOLD STANDARD")
    print("="*60)

def pause():
    input("\nPress Enter to continue...")

def main_menu():
    while True:
        print_header()
        
        menu = [
            ["1", "UPDATE UNIVERSE", "Fetch latest Midcap list & Liquidity"],
            ["2", "RUN SCANNER V8", "THE GOLD STANDARD (48d Sortino)"],
            ["3", "STRATEGY HEALTH", "Drift, Sharpe Decay & Risk Alerts"],
            ["4", "MANAGE PORTFOLIO", "Rebalance V8 / v5 Accounts"],
            ["5", "LIVE DASHBOARD", "View P&L and All Holdings"],
            ["6", "RUN LEGACY SCANS", "Execute V2 -> V6 Sequentially"],
            ["0", "EXIT", "Close Application"]
        ]
        
        print(tabulate(menu, headers=["#", "MODULE", "DESCRIPTION"], tablefmt="fancy_grid"))
        
        choice = input("\nSELECT OPTION (0-6): ").strip()
        
        if choice == "1":
            import_csv_universe.import_csv()
            update_universe.update()
            pause()
        elif choice == "2":
            scanner_v8_final.main()
            pause()
        elif choice == "3":
            health_monitor.main()
            pause()
        elif choice == "4":
            manager.main()
            pause()
        elif choice == "5":
            track_performance.main()
            pause()
        elif choice == "6":
            print("\n>>> STARTING LEGACY BATCH RUN: V1 -> V6 <<<\n")
            time.sleep(1)
            scanner_v1_legacy.main()
            scanner_v2.main()
            scanner_v3.main()
            scanner_v4.main()
            scanner_v5.main()
            scanner_v6.main()
            print("\n>>> ALL LEGACY SCANNERS COMPLETED <<<")
            pause()
        elif choice == "0":
            sys.exit()

if __name__ == "__main__":
    main_menu()

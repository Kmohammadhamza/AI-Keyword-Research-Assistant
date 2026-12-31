"""Command line: python main.py "machine learning" --competitors competitors.txt"""

import argparse

from keyword_assistant import KeywordResearchAssistant


def main():
    parser = argparse.ArgumentParser(description="AI Keyword Research Assistant")
    parser.add_argument("seed", nargs="?", default="machine learning")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--competitors", help="text file, one competitor keyword per line")
    args = parser.parse_args()

    assistant = KeywordResearchAssistant()
    assistant.research(args.seed)
    assistant.cluster(args.clusters)
    print(assistant.report())

    if args.competitors:
        with open(args.competitors, encoding="utf-8") as f:
            result = assistant.competitor_gap(f)
        print("\nKeyword gaps (competitor has them, you do not):")
        for gap in result["gaps"]:
            print(f"  {gap['keyword']} | {gap['intent']} | score {gap['priority_score']}")
        print("Shared:", ", ".join(result["shared"]) or "none")

    print("\nSaved:", assistant.export_csv(), "and", assistant.export_excel())


if __name__ == "__main__":
    main()

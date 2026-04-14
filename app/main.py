"""
Main - CLI for decision agent
"""

import sys
from app.agent.router import create_router


def main(args=None):
    """Run the agent"""
    if args is None:
        args = sys.argv[1:]
    
    router = create_router()
    
    if args:
        # Single question
        question = " ".join(args)
        result = router.handle(question)
        print(f"\n{result}")
    else:
        # Interactive
        print("\n🤖 Decision Agent")
        print("=" * 60)
        print("Examples: 'React vs Python', 'Should I learn AI?'")
        print("Type 'exit' to quit\n")
        
        while True:
            try:
                q = input("📝 You: ").strip()
                if not q:
                    continue
                if q.lower() in ["exit", "quit"]:
                    print("👋 Goodbye!")
                    break
                
                result = router.handle(q)
                print(f"\n✨ Result:\n{result}\n")
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()

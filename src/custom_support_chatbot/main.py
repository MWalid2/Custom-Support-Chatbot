import uuid
from langchain_core.messages import ToolMessage
from custom_support_chatbot.tools.utilities import _print_event
from custom_support_chatbot.db_setup import db, update_dates
from custom_support_chatbot.agent.graph_builder import part_3_graph

def main():
    print("\n🛫 Welcome to the Swiss Airlines Support Assistant!")
    print("Type 'exit' or 'quit' to end the conversation.\n")

    # Update DB with latest backup
    db_instance = update_dates(db)

    # Generate a unique conversation ID
    thread_id = str(uuid.uuid4())

    # Configuration for the assistant
    config = {
        "configurable": {
            "passenger_id": "3442 587242",
            "thread_id": thread_id,
        }
    }

    _printed = set()

    while True:
        message = input("👤 You: ")

        if message.lower() in ["exit", "quit"]:
            print("\n👋 Goodbye! Have a great flight!\n")
            break

        # Stream the assistant's responses
        try:

            events = part_3_graph.stream(
                {
                    "messages": [("user", message)]
                },
                config,
                stream_mode="values"
            )

            for event in events:
                _print_event(event, _printed)
            snapshot = part_3_graph.get_state(config)
            while snapshot.next:
                # We have an interrupt! The agent is trying to use a tool, and the user can approve or deny it
                # Note: This code is all outside of your graph. Typically, you would stream the output to a UI.
                # Then, you would have the frontend trigger a new run via an API call when the user has provided input.
                try:
                    user_input = input(
                        "Do you approve of the above actions? Type 'y' to continue;"
                        " otherwise, explain your requested changed.\n\n"
                    )
                except:
                    user_input = "y"
                if user_input.strip() == "y":
                    # Just continue
                    result = part_3_graph.invoke(
                        None,
                        config,
                    )
                else:
                    # Satisfy the tool invocation by
                    # providing instructions on the requested changes / change of mind
                    result = part_3_graph.invoke(
                        {
                            "messages": [
                                ToolMessage(
                                    tool_call_id=event["messages"][-1].tool_calls[0]["id"],
                                    content=f"API call denied by user. Reasoning: '{user_input}'. Continue assisting, accounting for the user's input.",
                                )
                            ]
                        },
                        config,
                    )
                snapshot = part_3_graph.get_state(config)

        except Exception as e:
            print(f"\n❌ Error: {e}\n")

if __name__ == "__main__":
    main()

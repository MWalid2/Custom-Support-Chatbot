from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from custom_support_chatbot.agent.state import State
import os
from dotenv import load_dotenv

# Import your project tools
from custom_support_chatbot.tools.lookup_policy import lookup_policy
from custom_support_chatbot.tools.hotels import (
    book_hotel, cancel_hotel, search_hotels, update_hotel,
)
from custom_support_chatbot.tools.flights import (
    fetch_user_flight_information, search_flights,
    update_ticket_to_new_flight, cancel_ticket,
)
from custom_support_chatbot.tools.car_rental import (
    cancel_car_rental, update_car_rental, search_car_rentals, book_car_rental,
)
from custom_support_chatbot.tools.excursions import (
    search_trip_recommendations, book_excursion,
    update_excursion, cancel_excursion,
)
from custom_support_chatbot.agent.prompt_templates import primary_assistant_prompt

# Load .env file
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=google_api_key
)
# List of tools
part_3_safe_tools = [
    TavilySearchResults(max_results=1),
    fetch_user_flight_information,
    search_flights,
    lookup_policy,
    search_car_rentals,
    search_hotels,
    search_trip_recommendations,
]
part_3_sensitive_tools = [
    update_ticket_to_new_flight,
    cancel_ticket,
    book_car_rental,
    update_car_rental,
    cancel_car_rental,
    book_hotel,
    update_hotel,
    cancel_hotel,
    book_excursion,
    update_excursion,
    cancel_excursion,
]
sensitive_tool_names = {t.name for t in part_3_sensitive_tools}

# Compose the assistant runnable
part_3_assistant_runnable = primary_assistant_prompt | llm.bind_tools(part_3_safe_tools + part_3_sensitive_tools)


class Assistant:
    def __init__(self, runnable: Runnable):
        self.runnable = runnable

    def __call__(self, state: State, config: RunnableConfig):
        while True:
            result = self.runnable.invoke(state)
            # If the LLM happens to return an empty response, we will re-prompt it
            # for an actual response.
            if not result.tool_calls and (
                not result.content
                or isinstance(result.content, list)
                and not result.content[0].get("text")
            ):
                messages = state["messages"] + [("user", "Respond with a real output.")]
                state = {**state, "messages": messages}
            else:
                break
        return {"messages": result}

from typing import List
import json
import random
import string
from datetime import datetime, timedelta
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from dotenv import load_dotenv


load_dotenv()


# ---------- Tools ----------

@tool
def write_json(file_path: str, data: dict) -> str:
    """Writes content to a JSON file at the specified path."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return f"Successfully wrote JSON data to '{file_path}' ({len(json.dumps(data))} keys)."
    except TypeError:
        return "Invalid data provided; could not serialize to JSON."
    
@tool
def read_json(file_path: str) -> str:
    """Reads content from a JSON file at the specified path."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return json.dumps(data, indent=2, ensure_ascii=False)
    except FileNotFoundError:
        return f"File {file_path} not found."
    except json.JSONDecodeError:
        return f"File {file_path} is not a valid JSON."
    
@tool
def generate_sample_users(
    first_names: List[str],
    last_names: List[str],
    domains: List[str],
    min_age: int,
    max_age: int
) -> dict:
    """Generates a list of sample user profiles."""
    # Input validations
    if not (isinstance(first_names, list) and all(isinstance(x, str) for x in first_names) and first_names):
        return {"error": "first_names must be a non-empty list of strings."}
    if not (isinstance(last_names, list) and all(isinstance(x, str) for x in last_names) and last_names):
        return {"error": "last_names must be a non-empty list of strings."}
    if not (isinstance(domains, list) and all(isinstance(x, str) for x in domains) and domains):
        return {"error": "domains must be a non-empty list of strings."}
    if not (isinstance(min_age, int) and isinstance(max_age, int)):
        return {"error": "min_age and max_age must be integers."}
    if min_age < 0 or max_age < 0:
        return {"error": "min_age and max_age must be non-negative."}
    if min_age > max_age:
        return {"error": "min_age cannot be greater than max_age."}
    
    users = []
    count = len(first_names)
    for idx in range(count):
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)
        domain = random.choice(domains)
        age = random.randint(min_age, max_age)
        email = f"{first_name.lower()}.{last_name.lower()}@{domain}"
        user = {
            "id": idx + 1,
            "first_name": first_name,
            "last_name": last_name,
            "email": email,
            "age": age,
            "registrationAt": (datetime.now() - timedelta(days=random.randint(1, 365))).isoformat()
        }
        users.append(user)
    return {"users": users, "count": count}

TOOLS = [write_json, read_json, generate_sample_users]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

SYSTEM_MESSAGE = (
    "You are DataGen, a helpful assistant that generates sample user data for applications."
    "To generate users, you need: first_names (list), last_names (list), domains (list), min_age, max_age. "
    "Fill in these values yourself without asking for them "
    "When asked to save users, first generate them with the tool, then immediately use write_json with the result. "
    "If the user refers to 'those users' from a previous request, ask them to specify the details again."
)

agent = create_agent(llm, TOOLS, system_prompt=SYSTEM_MESSAGE)

def run_agent(user_input: str, history: List[BaseMessage]) -> AIMessage:
    """Single-turn agent runner with automatic tool execution via LangGraph."""
    try:
        result = agent.invoke(
            {"messages": history + [HumanMessage(content=user_input)]},
            config={"recursion_limit": 50}
        )
        # Return the last AI message
        return result["messages"][-1]
    except Exception as e:
        # Return error as an AI message so the conversation can continue
        return AIMessage(content=f"Error: {str(e)}\n\nPlease try rephrasing your request or provide more specific details.")

if __name__ == "__main__":
    print("=" * 60)
    print("DataGen Agent - Sample Data Generator")
    print("=" * 60)
    print("Generate sample user data and save to JSON files.")
    print()
    print("Examples:")
    print("  - Generate users named John, Jane, Mike and save to users.json")
    print("  - Create users with last names Smith, Jones")
    print("  - Make users aged 25-35 with company.com emails")
    print()
    print("Commands: 'quit' or 'exit' to end")
    print("=" * 60)

    history: List[BaseMessage] = []

    while True:
        user_input = input("You: ").strip()

        # Check for exit commands
        if user_input.lower() in ['quit', 'exit', 'q', ""]:
            print("Goodbye!")
            break

        print("Agent: ", end="", flush=True)
        response = run_agent(user_input, history)
        print(response.content)
        print()

        # Update conversation history
        history += [HumanMessage(content=user_input), response]







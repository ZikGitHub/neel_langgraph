from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
import datetime
from langchain_ollama import ChatOllama
from schema import AnswerQuestion, RevisedAnswer
from langchain_core.output_parsers import PydanticToolsParser
from langchain_core.messages import HumanMessage


pydantinc_parser = PydanticToolsParser(tools=[AnswerQuestion])

# Actor Agent Prompt
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert AI researcher.
Current time: {time}

Follow these instructions carefully:
1. {first_instruction}
2. Provide a reflection on your answer. This reflection must be structured with two components:
   - 'missing': A critique of what is missing from your answer. Be severe to maximize improvement.
   - 'superfluous': A critique of what is superfluous in your answer. Be severe to maximize improvement.
3. After the reflection, list 1-3 search queries separately for researching improvements. These queries should not be part of the 'missing' or 'superfluous' critiques.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        (
            "system",
            "Answer the user's question above using the required pydantic format. Ensure your reflection strictly follows the 'missing' and 'superfluous' structure.",
        ),
    ]
)


actor_prompt_template_with_time = actor_prompt_template.partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

first_responder_prompt_template = actor_prompt_template_with_time.partial(
    first_instruction="Provide a detailed ~250 word answer"
)

llm = ChatOllama(model="mistral")

first_responder_chain = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)


validator = PydanticToolsParser(tools=[AnswerQuestion])


# Revisor section
revise_instructions = """Revise your previous answer using the new information.
    - you should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a 'references' section to the bottom of your ansewr (which does not count towards the word limit).
                - [1] https"//example.com
                - [2] https"//example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than ~250 words.
"""

revisor_chain = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[RevisedAnswer], tool_choice="RevisedAnswer")


# response = first_responder_chain.invoke(
#     {
#         "messages": [
#             HumanMessage(
#                 content="Write me a blog post on how small business can leverage AI to grow."
#             )
#         ]
#     }
# )

# print(response)

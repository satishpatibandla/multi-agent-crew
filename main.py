import os
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

# Set up the local Ollama model
# We use ChatOpenAI because it's compatible with Ollama's OpenAI-compatible API
# Make sure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull gemma:2b`)

os.environ["OPENAI_API_KEY"] = "NA"
os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"
os.environ["OPENAI_BASE_URL"] = "http://localhost:11434/v1"
os.environ["OPENAI_MODEL_NAME"] = "gemma:2b"

llm = ChatOpenAI(
    model="gemma:2b",
    base_url="http://localhost:11434/v1",
    api_key="NA"
)

# Define your agents with roles and goals
researcher = Agent(
  role='Senior Research Analyst',
  goal='Uncover cutting-edge developments in AI and Data Science',
  backstory="""You work at a leading tech think tank.
  Your expertise lies in identifying emerging trends.
  You have a knack for dissecting complex data and presenting actionable insights.""",
  verbose=False,
  allow_delegation=False,
  llm=llm
)

writer = Agent(
  role='Tech Content Strategist',
  goal='Craft compelling content on tech advancements',
  backstory="""You are a renowned Content Strategist, known for your insightful and engaging articles.
  You transform complex concepts into compelling narratives.""",
  verbose=False,
  allow_delegation=False,
  llm=llm
)

# Create tasks for your agents
task1 = Task(
  description="""Conduct a comprehensive analysis of the latest advancements in AI in 2024.
  Identify key trends, breakthrough technologies, and potential industry impacts.""",
  expected_output="Full analysis report in bullet points",
  agent=researcher
)

task2 = Task(
  description="""Using the insights provided, develop an engaging blog post
  that highlights the most significant AI advancements.
  Your post should be informative yet accessible to a general tech-savvy audience.
  Make it sound cool, avoid complex words so it doesn't sound like AI.""",
  expected_output="Full blog post of at least 4 paragraphs",
  agent=writer
)

# Instantiate your crew with a sequential process
crew = Crew(
  agents=[researcher, writer],
  tasks=[task1, task2],
  verbose=False,
)

# Get your crew to work!
result = crew.kickoff()

print("######################")
print(result)

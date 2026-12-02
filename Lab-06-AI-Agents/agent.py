import os
import time
import glob
import platform
import subprocess
import datetime
import psutil
import pyautogui
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# 1. Tools නිර්මාණය කිරීම
@tool
def open_calculator(expression: str) -> str:
    """Opens Windows Calculator and calculates a math expression (e.g., '7*4' or '25*4')."""
    print(f"[EXECUTING] Opening Windows Calculator for: {expression}")
    subprocess.Popen("calc.exe")
    time.sleep(1.5)
    pyautogui.write(expression, interval=0.1)
    pyautogui.press("enter")
    try:
        result = eval(expression)
        return f"Entered {expression} into Windows Calculator. Result: {result}"
    except Exception:
        return f"Entered {expression} into Windows Calculator."

@tool
def get_current_datetime() -> str:
    """Retrieves the current date and time."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def open_notepad_and_write(text: str) -> str:
    """Opens Windows Notepad and writes the provided text."""
    subprocess.Popen("notepad.exe")
    time.sleep(1.5)
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: '{text}'"

@tool
def search_files(directory: str, pattern: str = "*.pdf") -> str:
    """Searches for files matching a pattern (e.g., '*.pdf') in a specified directory."""
    matches = glob.glob(os.path.join(directory, "**", pattern), recursive=True)
    return "\n".join(matches[:10]) if matches else f"No files matching '{pattern}' found in {directory}."

@tool
def create_text_file(filepath: str, content: str) -> str:
    """Creates a text file at the specified filepath with the given content."""
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully created file at {filepath}."

@tool
def get_system_info() -> str:
    """Retrieves operating system, processor, and memory specifications."""
    mem_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    return f"OS: {platform.system()} {platform.release()} | Processor: {platform.processor()} | RAM: {mem_gb} GB"

# 2. LLM සහ Tools සම්බන්ධ කිරීම
tools = [open_calculator, get_current_datetime, open_notepad_and_write, search_files, create_text_file, get_system_info]
tool_map = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

# 3. Agent Execution Loop
print("=== MULTI-TOOL AI AGENT (Type 'exit' to quit) ===")
while True:
    query = input("\nYou: ")
    if query.lower() == "exit":
        break

    messages = [
        SystemMessage(content="You are a helpful AI agent. Always use the appropriate tool when asked to calculate, check date/time, open Notepad, search/create files, or check system specs."),
        HumanMessage(content=query)
    ]
    ai_msg = llm.invoke(messages)
    messages.append(ai_msg)

    if ai_msg.tool_calls:
        for tc in ai_msg.tool_calls:
            print(f"[TOOL SELECTED] {tc['name']}")
            print(f"[TOOL ARGUMENTS] {tc['args']}")
            result = tool_map[tc['name']].invoke(tc['args'])
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=tc['id']))
        final_response = llm.invoke(messages)
        print(f"\nAgent: {final_response.content}")
    else:
        print(f"\nAgent: {ai_msg.content}")
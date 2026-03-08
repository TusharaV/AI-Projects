"""Simplified version of agents.py for testing - sequential execution"""
from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from typing import TypedDict, Dict, Any, Optional
import json

class AgentState(TypedDict):
    role: str
    work_context: str
    wake_up_time: str
    finish_work_time: str
    meetings: str
    energy_level: str
    personal_tasks: str
    exercise_time: str
    sleep_time: str
    intake_analysis: Optional[str]
    learning_suggestions: Optional[str]
    health_suggestions: Optional[str]
    schedule: Optional[str]
    final_output: Optional[Dict[str, Any]]

def create_agent_system_simple(api_key: str):
    """Create a simplified sequential agent system for testing"""
    
    llm = ChatAnthropic(
        model="claude-sonnet-4-5-20250929",  # Claude Sonnet 4 (as specified by user)
        api_key=api_key,
        temperature=0.7
    )
    
    def get_response_content(response):
        """Helper function to extract content from LLM response"""
        if hasattr(response, 'content'):
            return response.content
        return str(response)
    
    def intake_agent(state: AgentState) -> AgentState:
        """Reads and analyzes all form inputs"""
        try:
            prompt = f"""You are the INTAKE AGENT. Analyze this person's day:

Role: {state.get('role', '')}
Work Context: {state.get('work_context', '')}
Wake Up: {state.get('wake_up_time', '')}
Finish Work: {state.get('finish_work_time', '')}
Meetings: {state.get('meetings', '')}
Energy Level: {state.get('energy_level', '')}
Personal Tasks: {state.get('personal_tasks', '')}
Exercise Time: {state.get('exercise_time', '')}
Sleep Time: {state.get('sleep_time', '')}

Provide a brief structured analysis."""
            
            messages = [
                SystemMessage(content="You are a helpful intake agent."),
                HumanMessage(content=prompt)
            ]
            
            response = llm.invoke(messages)
            content = get_response_content(response)
            
            new_state = dict(state)
            new_state["intake_analysis"] = content
            return new_state
        except Exception as e:
            print(f"Error in intake_agent: {e}")
            raise
    
    def learning_agent(state: AgentState) -> AgentState:
        """Suggests learning tasks"""
        try:
            intake = state.get('intake_analysis', '')
            prompt = f"""Based on role: {state.get('role', '')} and context: {state.get('work_context', '')}, suggest 2 learning resources.

Return JSON array: [{{"resource_name": "...", "platform": "...", "topic": "...", "relevance": "...", "estimated_time": "..."}}]"""
            
            messages = [
                SystemMessage(content="You are a learning advisor."),
                HumanMessage(content=prompt)
            ]
            
            response = llm.invoke(messages)
            content = get_response_content(response)
            
            # Try to parse JSON
            try:
                if "```json" in content:
                    json_start = content.find("```json") + 7
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                elif "```" in content:
                    json_start = content.find("```") + 3
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                learning_data = json.loads(content)
            except:
                learning_data = [{"resource_name": content[:50], "platform": "N/A", "topic": "N/A", "relevance": "N/A", "estimated_time": "N/A"}]
            
            new_state = dict(state)
            new_state["learning_suggestions"] = json.dumps(learning_data) if isinstance(learning_data, list) else learning_data
            return new_state
        except Exception as e:
            print(f"Error in learning_agent: {e}")
            raise
    
    def health_agent(state: AgentState) -> AgentState:
        """Suggests workouts"""
        try:
            prompt = f"""Energy level: {state.get('energy_level', '')}, Exercise time: {state.get('exercise_time', '')}. Suggest a workout.

Return JSON: {{"workout_type": "...", "reasoning": "...", "recommended_time": "...", "duration": "..."}}"""
            
            messages = [
                SystemMessage(content="You are a fitness advisor."),
                HumanMessage(content=prompt)
            ]
            
            response = llm.invoke(messages)
            content = get_response_content(response)
            
            try:
                if "```json" in content:
                    json_start = content.find("```json") + 7
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                elif "```" in content:
                    json_start = content.find("```") + 3
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                health_data = json.loads(content)
            except:
                health_data = {"workout_type": content[:50], "reasoning": "N/A", "recommended_time": "N/A", "duration": "N/A"}
            
            new_state = dict(state)
            new_state["health_suggestions"] = json.dumps(health_data) if isinstance(health_data, dict) else health_data
            return new_state
        except Exception as e:
            print(f"Error in health_agent: {e}")
            raise
    
    def scheduler_agent(state: AgentState) -> AgentState:
        """Creates schedule"""
        try:
            learning = state.get('learning_suggestions', '')
            health = state.get('health_suggestions', '')
            
            prompt = f"""Create a schedule from {state.get('wake_up_time', '')} to {state.get('sleep_time', '')}.

Meetings: {state.get('meetings', '')}
Learning: {learning}
Health: {health}

Return JSON array: [{{"time": "HH:MM", "activity": "...", "emoji": "...", "type": "..."}}]"""
            
            messages = [
                SystemMessage(content="You are a scheduling expert."),
                HumanMessage(content=prompt)
            ]
            
            response = llm.invoke(messages)
            content = get_response_content(response)
            
            try:
                if "```json" in content:
                    json_start = content.find("```json") + 7
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                elif "```" in content:
                    json_start = content.find("```") + 3
                    json_end = content.find("```", json_start)
                    content = content[json_start:json_end].strip()
                schedule_data = json.loads(content)
            except:
                schedule_data = [{"time": state.get('wake_up_time', ''), "activity": "Schedule generation failed", "emoji": "⏰", "type": "personal"}]
            
            new_state = dict(state)
            new_state["schedule"] = json.dumps(schedule_data) if isinstance(schedule_data, list) else schedule_data
            return new_state
        except Exception as e:
            print(f"Error in scheduler_agent: {e}")
            raise
    
    def supervisor_agent(state: AgentState) -> AgentState:
        """Combines outputs"""
        try:
            schedule_str = state.get('schedule', '[]')
            learning_str = state.get('learning_suggestions', '[]')
            health_str = state.get('health_suggestions', '{}')
            
            # Parse strings
            try:
                schedule_data = json.loads(schedule_str) if isinstance(schedule_str, str) else schedule_str
            except:
                schedule_data = []
            
            try:
                learning_data = json.loads(learning_str) if isinstance(learning_str, str) else learning_str
            except:
                learning_data = []
            
            try:
                health_data = json.loads(health_str) if isinstance(health_str, str) else health_str
            except:
                health_data = {}
            
            final_data = {
                "summary": state.get('intake_analysis', 'Your personalized schedule is ready!'),
                "schedule": schedule_data if isinstance(schedule_data, list) else [],
                "learning": learning_data if isinstance(learning_data, list) else [],
                "exercise": health_data if isinstance(health_data, dict) else {},
                "notes": ""
            }
            
            new_state = dict(state)
            new_state["final_output"] = final_data
            return new_state
        except Exception as e:
            print(f"Error in supervisor_agent: {e}")
            raise
    
    # Build sequential graph (no parallel execution)
    workflow = StateGraph(AgentState)
    workflow.add_node("intake", intake_agent)
    workflow.add_node("learning", learning_agent)
    workflow.add_node("health", health_agent)
    workflow.add_node("scheduler", scheduler_agent)
    workflow.add_node("supervisor", supervisor_agent)
    
    workflow.set_entry_point("intake")
    workflow.add_edge("intake", "learning")
    workflow.add_edge("learning", "health")
    workflow.add_edge("health", "scheduler")
    workflow.add_edge("scheduler", "supervisor")
    workflow.add_edge("supervisor", END)
    
    return workflow.compile()

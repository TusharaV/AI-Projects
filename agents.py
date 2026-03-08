from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from typing import TypedDict, List, Dict, Any, Optional
import json
import base64
import os
import io
try:
    from PyPDF2 import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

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
    resume_base64: Optional[str]
    resume_filename: Optional[str]
    intake_analysis: Optional[str]
    learning_suggestions: Optional[str]
    health_suggestions: Optional[str]
    career_analysis: Optional[str]
    learning_path: Optional[str]
    schedule: Optional[str]
    final_output: Optional[Dict[str, Any]]

def create_agent_system(api_key: str):
    """Create the multi-agent LangGraph system"""
    
    # Initialize Claude model - using Claude Sonnet 4
    llm = ChatAnthropic(
        model="claude-sonnet-4-5-20250929",  # Claude Sonnet 4 (as specified by user)
        api_key=api_key,
        temperature=0.7
    )
    
    def get_response_content(response):
        """Helper function to extract content from LLM response"""
        try:
            # LangChain ChatAnthropic returns AIMessage objects
            if hasattr(response, 'content'):
                content = response.content
                if isinstance(content, str):
                    return content
                elif isinstance(content, list):
                    # Handle case where content might be a list
                    return ' '.join(str(item) for item in content)
                return str(content)
            elif isinstance(response, str):
                return response
            elif hasattr(response, 'text'):
                return response.text
            elif hasattr(response, 'message') and hasattr(response.message, 'content'):
                return response.message.content
            else:
                # Fallback: try to convert to string
                return str(response)
        except Exception as e:
            print(f"Error extracting response content: {e}")
            print(f"Response type: {type(response)}")
            print(f"Response attributes: {dir(response)}")
            return str(response)
    
    # Define agent functions
    def intake_agent(state: AgentState) -> AgentState:
        """Reads and analyzes all form inputs"""
        try:
            prompt = f"""You are the INTAKE AGENT. Your job is to read and understand the person's day.

Role: {state.get('role', '')}
Work Context: {state.get('work_context', '')}
Wake Up Time: {state.get('wake_up_time', '')}
Finish Work Time: {state.get('finish_work_time', '')}
Meetings: {state.get('meetings', '')}
Energy Level: {state.get('energy_level', '')}
Personal Tasks: {state.get('personal_tasks', '')}
Exercise Time Preference: {state.get('exercise_time', '')}
Sleep Time: {state.get('sleep_time', '')}

Analyze this information and provide a structured summary that includes:
1. The person's role and work context
2. Their schedule constraints (wake up, work end, sleep)
3. Their meetings and commitments
4. Their energy level and what that means for activities
5. Available time slots for learning and exercise
6. Personal tasks that need to be scheduled

Return a clear, structured analysis."""
            
            messages = [
                SystemMessage(content="You are a helpful intake agent that analyzes user inputs for daily planning."),
                HumanMessage(content=prompt)
            ]
            
            response = llm.invoke(messages)
            content = get_response_content(response)
            
            # Return only the key we update (required for parallel nodes)
            return {"intake_analysis": content}
        except Exception as e:
            print(f"Error in intake_agent: {e}")
            raise
    
    def learning_agent(state: AgentState) -> AgentState:
        """Suggests specific learning resources matching today's learning path task"""
        try:
            intake_analysis = state.get('intake_analysis') or ''

            # Get today's task from career agent's learning path
            learning_path_data = state.get('learning_path', '{}')
            todays_task = ""
            platform_hint = ""
            try:
                if learning_path_data:
                    lp = json.loads(learning_path_data) if isinstance(learning_path_data, str) else learning_path_data
                    todays_task = lp.get('todays_task', '')
                    platform_hint = lp.get('platform', '')
            except:
                pass

            # If no today's task from career agent, fallback to generic
            if not todays_task:
                todays_task = "AI QA testing fundamentals"

            prompt = f"""You are the LEARNING AGENT. Suggest 2-3 specific learning RESOURCES for this exact task:

TODAY'S LEARNING TASK: {todays_task}
Platform hint: {platform_hint}
Role: {state.get('role', '')}

Provide resources that directly help complete "{todays_task}". Examples:
- If task is "Install Playwright" → suggest Playwright docs, setup tutorials
- If task is "Write UI tests" → suggest UI testing tutorials, Playwright examples

For each resource, provide:
1. Exact resource name (real searchable name)
2. Platform (YouTube, official docs, Udemy, etc.)
3. Specific topic covered
4. Why it helps complete today's task
5. Estimated time (minutes)

IMPORTANT: Resources must directly match the task "{todays_task}"

Return ONLY JSON array:
[
  {{
    "resource_name": "...",
    "platform": "...",
    "topic": "...",
    "relevance": "...",
    "estimated_time": "..."
  }}
]"""
            
            messages = [
                SystemMessage(content="You are a learning advisor that suggests specific, actionable learning resources."),
                HumanMessage(content=prompt)
            ]
            
            response = llm.invoke(messages)
            content = get_response_content(response)
            
            # Try to parse JSON from response
            try:
                # Extract JSON if wrapped in markdown code blocks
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
                # Fallback: return as string if JSON parsing fails
                learning_data = content
            
            # Return only the key we update (required for parallel nodes)
            return {"learning_suggestions": json.dumps(learning_data) if isinstance(learning_data, list) else learning_data}
        except Exception as e:
            print(f"Error in learning_agent: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def health_agent(state: AgentState) -> AgentState:
        """Suggests workouts based on energy level and available time"""
        try:
            intake_analysis = state.get('intake_analysis') or ''
            prompt = f"""You are the HEALTH AGENT. Based on energy level and available time, suggest a specific workout or yoga routine.

Energy Level: {state.get('energy_level', '')}
Exercise Time Preference: {state.get('exercise_time', '')}
Intake Analysis: {intake_analysis}

Guidelines:
- Low energy = gentle stretching or 10 minute yoga routine
- Medium energy = 20-30 minute home workout
- High energy = 30-45 minute run or full workout

Provide:
1. Specific workout type (e.g., "10-minute gentle yoga flow", "20-minute bodyweight HIIT", "5K run")
2. Why it matches their energy level
3. Best time slot recommendation based on their schedule
4. Estimated duration

Format as JSON:
{{
  "workout_type": "...",
  "reasoning": "...",
  "recommended_time": "...",
  "duration": "..."
}}"""
            
            messages = [
                SystemMessage(content="You are a fitness advisor that suggests workouts based on energy levels and schedule."),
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
                
                health_data = json.loads(content)
            except:
                health_data = content
            
            # Return only the key we update (required for parallel nodes)
            return {"health_suggestions": json.dumps(health_data) if isinstance(health_data, dict) else health_data}
        except Exception as e:
            print(f"Error in health_agent: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def career_agent(state: AgentState) -> AgentState:
        """Analyzes resume and builds personalized 90-day learning path"""
        try:
            from datetime import datetime

            resume_base64 = state.get('resume_base64')
            resume_filename = state.get('resume_filename')
            role = state.get('role', '')

            # File paths
            curriculum_file = "curriculum.json"
            progress_file = "learning_progress.json"

            # Check if curriculum already exists
            curriculum_exists = os.path.exists(curriculum_file)
            curriculum = None
            curriculum_has_tasks = False

            if curriculum_exists:
                try:
                    with open(curriculum_file, 'r') as f:
                        curriculum = json.load(f)
                    # Check if curriculum actually has tasks
                    tasks_list = curriculum.get("tasks", [])
                    curriculum_has_tasks = len(tasks_list) > 0
                    if not curriculum_has_tasks:
                        print("⚠️ Curriculum exists but has no tasks - will regenerate if resume provided")
                except:
                    curriculum = None
                    curriculum_exists = False

            # Load or initialize progress file
            default_progress = {
                "current_day": 0,
                "tasks_completed": [],
                "last_task_date": None,
                "role": ""
            }

            if os.path.exists(progress_file):
                try:
                    with open(progress_file, 'r') as f:
                        progress = json.load(f)
                    for key in default_progress:
                        if key not in progress:
                            progress[key] = default_progress[key]
                except:
                    progress = default_progress.copy()
            else:
                progress = default_progress.copy()

            # If no valid curriculum AND no resume uploaded, show upload message
            if not curriculum_has_tasks and not resume_base64:
                return {
                    "career_analysis": None,
                    "learning_path": json.dumps({
                        "no_resume": True,
                        "message": "Upload your resume to get your personalized learning path"
                    })
                }

            # Extract text from resume (only if provided)
            resume_text = ""
            if resume_base64:
                try:
                    resume_bytes = base64.b64decode(resume_base64)
                    if resume_filename and resume_filename.lower().endswith('.pdf'):
                        if PDF_AVAILABLE:
                            pdf_reader = PdfReader(io.BytesIO(resume_bytes))
                            resume_text = "\n".join([page.extract_text() for page in pdf_reader.pages])
                            print(f"📄 Resume extracted from PDF: {len(resume_text)} chars")
                        else:
                            resume_text = "[PDF content - install PyPDF2]"
                    elif resume_filename and resume_filename.lower().endswith('.docx'):
                        if DOCX_AVAILABLE:
                            doc = Document(io.BytesIO(resume_bytes))
                            resume_text = "\n".join([para.text for para in doc.paragraphs])
                            print(f"📄 Resume extracted from DOCX: {len(resume_text)} chars")
                        else:
                            resume_text = "[Word content - install python-docx]"
                    # Log first 500 chars of resume for debugging
                    if resume_text and not resume_text.startswith("["):
                        print(f"📄 Resume preview: {resume_text[:500]}...")
                except Exception as e:
                    print(f"Error extracting resume: {e}")
                    resume_text = ""

            today = datetime.now().strftime("%Y-%m-%d")

            print(f"📋 Career Agent Status: curriculum_has_tasks={curriculum_has_tasks}, resume_provided={bool(resume_base64)}, resume_text_length={len(resume_text)}")

            # FIRST RUN or REGENERATE: Generate 90-day curriculum from resume
            # This runs if: no curriculum exists, OR curriculum has empty tasks
            if not curriculum_has_tasks and resume_text:
                print("🚀 Generating personalized 90-day curriculum from resume...")

                # Step 1: Analyze resume deeply
                analysis_prompt = f"""Analyze this resume for an AI QA career path:

ROLE: {role}
RESUME:
{resume_text[:3000]}

Extract and return ONLY this JSON:
{{"skills":["current skill 1","skill 2"],"tools":["tool 1","tool 2"],"years":5,"gaps":["AI skill gap 1","gap 2","gap 3"]}}

For gaps, compare against AI QA job market requirements:
- LLM testing, prompt engineering, AI agents
- LangChain, LangGraph, RAG systems
- ML model evaluation, bias testing
- Vector databases, embeddings
- AI safety, guardrails, hallucination detection"""

                messages = [
                    SystemMessage(content="Return ONLY valid JSON. No markdown."),
                    HumanMessage(content=analysis_prompt)
                ]
                response = llm.invoke(messages)
                analysis_content = get_response_content(response)

                # Parse analysis
                try:
                    analysis_content = analysis_content.replace("```json", "").replace("```", "").strip()
                    first_brace = analysis_content.find("{")
                    last_brace = analysis_content.rfind("}")
                    if first_brace != -1 and last_brace != -1:
                        analysis_content = analysis_content[first_brace:last_brace + 1]
                    analysis = json.loads(analysis_content)
                except:
                    analysis = {"skills": [], "tools": [], "years": 0, "gaps": []}

                skills = analysis.get("skills", [])
                tools = analysis.get("tools", [])
                years = analysis.get("years", 0)
                gaps = analysis.get("gaps", [])

                # Log extracted skills for debugging
                print(f"\n{'='*50}")
                print(f"📊 RESUME ANALYSIS RESULTS:")
                print(f"{'='*50}")
                print(f"🎯 Role: {role}")
                print(f"📅 Years of experience: {years}")
                print(f"✅ Skills found ({len(skills)}): {', '.join(skills[:15])}")
                print(f"🔧 Tools found ({len(tools)}): {', '.join(tools[:10])}")
                print(f"❌ Skill gaps ({len(gaps)}): {', '.join(gaps[:10])}")
                print(f"{'='*50}\n")

                # Step 2: Generate 90-day plan based on gaps (in 9 batches of 10 days each)
                # Smaller batches = more reliable JSON generation
                all_tasks = []

                phase_focuses = [
                    "ML basics, supervised vs unsupervised learning, classification",
                    "Neural networks fundamentals, deep learning intro",
                    "LLM fundamentals, transformer architecture basics",
                    "Prompt engineering, few-shot learning, prompt patterns",
                    "LangChain basics, chains and agents introduction",
                    "RAG systems, vector databases, embeddings",
                    "AI agent testing, evaluation metrics, benchmarks",
                    "Production AI testing, safety testing, bias detection",
                    "Advanced: guardrails, hallucination detection, CI/CD for ML"
                ]

                for batch in range(9):
                    start_day = batch * 10 + 1
                    end_day = (batch + 1) * 10

                    curriculum_prompt = f"""Create exactly 10 daily learning tasks for days {start_day}-{end_day}.

ROLE: {role}
SKILLS TO BUILD: {phase_focuses[batch]}
SKILL GAPS: {', '.join(gaps[:5]) if gaps else 'AI/ML testing fundamentals'}

Return a JSON array with exactly 10 objects:
[
  {{"day": {start_day}, "task": "Learn X concept", "platform": "YouTube", "why": "Essential for {role}", "resources": [{{"name": "Video Title", "platform": "YouTube", "minutes": 30}}, {{"name": "Doc Name", "platform": "Docs", "minutes": 20}}]}},
  ...
]

Rules:
- day: integer from {start_day} to {end_day}
- task: string, max 50 chars
- platform: string (YouTube, Coursera, Udemy, Docs, etc.)
- why: string explaining relevance to {role}
- resources: array of exactly 2 objects with name, platform, minutes"""

                    messages = [
                        SystemMessage(content="You are a curriculum designer. Return ONLY a valid JSON array with exactly 10 task objects. No markdown, no explanation, just the JSON array."),
                        HumanMessage(content=curriculum_prompt)
                    ]

                    print(f"📝 Generating batch {batch + 1}/9 (days {start_day}-{end_day})...")

                    try:
                        response = llm.invoke(messages)
                        batch_content = get_response_content(response)
                        print(f"📝 Batch {batch + 1} response length: {len(batch_content)} chars")

                        # Clean up response
                        batch_content = batch_content.replace("```json", "").replace("```", "").strip()
                        first_bracket = batch_content.find("[")
                        last_bracket = batch_content.rfind("]")

                        if first_bracket == -1 or last_bracket == -1:
                            print(f"⚠️ Batch {batch + 1}: No JSON array found in response")
                            print(f"⚠️ Response preview: {batch_content[:200]}...")
                            continue

                        batch_content = batch_content[first_bracket:last_bracket + 1]
                        batch_tasks = json.loads(batch_content)
                        print(f"✅ Batch {batch + 1}: Parsed {len(batch_tasks)} tasks")

                        # Normalize batch tasks - handle both short and long field names
                        for item in batch_tasks:
                            # Get resources - might be "r" or "resources"
                            raw_resources = item.get("resources", item.get("r", []))
                            normalized_resources = []
                            if isinstance(raw_resources, list):
                                for res in raw_resources:
                                    normalized_resources.append({
                                        "name": res.get("name", res.get("n", "Resource")),
                                        "platform": res.get("platform", res.get("p", "Online")),
                                        "minutes": res.get("minutes", res.get("m", 30))
                                    })

                            # Handle both short and long field names
                            all_tasks.append({
                                "day": item.get("day", item.get("d", len(all_tasks) + 1)),
                                "task": item.get("task", item.get("t", "Learning task")),
                                "platform": item.get("platform", item.get("p", "Online")),
                                "why": item.get("why", item.get("w", f"Important for {role}")),
                                "resources": normalized_resources if normalized_resources else [
                                    {"name": "Online resource", "platform": "Web", "minutes": 30},
                                    {"name": "Practice exercises", "platform": "Hands-on", "minutes": 20}
                                ],
                                "completed": False
                            })

                    except json.JSONDecodeError as e:
                        print(f"❌ Batch {batch + 1} JSON parse error: {e}")
                        print(f"❌ Content causing error: {batch_content[:300]}...")
                    except Exception as e:
                        print(f"❌ Batch {batch + 1} error: {e}")
                        import traceback
                        traceback.print_exc()

                print(f"📊 Total tasks generated: {len(all_tasks)}")

                # Only save curriculum if we actually got tasks
                if not all_tasks:
                    print("❌ Failed to generate any tasks from LLM!")
                    return {
                        "career_analysis": None,
                        "learning_path": json.dumps({
                            "no_resume": True,
                            "message": "Failed to generate curriculum. Please try again."
                        })
                    }

                # Save curriculum to curriculum.json
                curriculum = {
                    "created_date": today,
                    "role": role,
                    "analysis": {
                        "skills": skills,
                        "tools": tools,
                        "years_experience": years,
                        "skill_gaps": gaps
                    },
                    "total_days": len(all_tasks),
                    "tasks": all_tasks
                }

                with open(curriculum_file, 'w') as f:
                    json.dump(curriculum, f, indent=2)

                print(f"✅ Saved {len(all_tasks)}-day curriculum to curriculum.json")

                # Initialize progress
                progress = {
                    "current_day": 1,
                    "tasks_completed": [],
                    "last_task_date": today,
                    "role": role
                }

                with open(progress_file, 'w') as f:
                    json.dump(progress, f, indent=2)

                # Return Day 1
                day1 = all_tasks[0]
                tomorrow = all_tasks[1]["task"] if len(all_tasks) > 1 else "Continue learning"

                return {
                    "career_analysis": json.dumps({
                        "skills_found": skills,
                        "skill_gaps": gaps,
                        "years_experience": years
                    }),
                    "learning_path": json.dumps({
                        "day_number": 1,
                        "total_days": len(all_tasks),
                        "progress_label": f"Day 1 of {len(all_tasks)}",
                        "todays_task": day1["task"],
                        "platform": day1["platform"],
                        "why_next": day1["why"],
                        "tomorrow_focus": tomorrow,
                        "resources": day1["resources"]
                    })
                }

            # SUBSEQUENT RUNS: Load from curriculum and track progress
            if curriculum and curriculum_has_tasks:
                tasks = curriculum.get("tasks", [])
                total_days = len(tasks)
                current_day = progress.get("current_day", 0)  # Default to 0, not 1
                last_task_date = progress.get("last_task_date")
                tasks_completed = progress.get("tasks_completed", [])
                saved_role = progress.get("role", role)

                print(f"📅 Progress check: current_day={current_day}, total_days={total_days}, last_task_date={last_task_date}")

                # Safety check: if no tasks, something went wrong
                if total_days == 0:
                    print("⚠️ Curriculum has no tasks!")
                    return {
                        "career_analysis": None,
                        "learning_path": json.dumps({
                            "no_resume": True,
                            "message": "Your curriculum is empty. Please upload your resume to generate a new learning path."
                        })
                    }

                # Same day - return same task (don't advance)
                if last_task_date == today and current_day > 0:
                    task_index = current_day - 1
                    if task_index < len(tasks):
                        current_task = tasks[task_index]
                        tomorrow = "Review and practice"
                        if task_index + 1 < len(tasks):
                            tomorrow = tasks[task_index + 1]["task"]

                        print(f"📌 Same day, returning Day {current_day} task: {current_task['task']}")

                        return {
                            "career_analysis": f"Day {current_day} of {total_days}",
                            "learning_path": json.dumps({
                                "day_number": current_day,
                                "total_days": total_days,
                                "progress_label": f"Day {current_day} of {total_days}",
                                "todays_task": current_task["task"],
                                "platform": current_task["platform"],
                                "why_next": current_task["why"],
                                "tomorrow_focus": tomorrow,
                                "resources": current_task.get("resources", []),
                                "tasks_completed": len(tasks_completed),
                                "tasks_remaining": total_days - current_day
                            })
                        }

                # New day - mark previous as complete (only if we have a previous day)
                if current_day > 0 and current_day <= len(tasks) and last_task_date and last_task_date != today:
                    prev_task = tasks[current_day - 1]
                    if prev_task["task"] not in tasks_completed:
                        tasks_completed.append(prev_task["task"])
                        tasks[current_day - 1]["completed"] = True
                        print(f"✅ Marked Day {current_day} as complete")

                # Calculate next day
                # If current_day is 0 (first run after curriculum created), start at day 1
                # Otherwise, increment to next day
                if current_day == 0:
                    next_day = 1
                elif last_task_date and last_task_date != today:
                    next_day = current_day + 1
                else:
                    next_day = current_day if current_day > 0 else 1

                print(f"📅 Moving to Day {next_day}")

                # Check if we've completed all days (only if we're trying to go PAST the last day)
                if next_day > total_days:
                    print(f"🎉 Journey complete! Day {next_day} > {total_days}")
                    return {
                        "career_analysis": "🎉 90-Day Learning Path Completed!",
                        "learning_path": json.dumps({
                            "day_number": total_days,
                            "total_days": total_days,
                            "progress_label": f"Day {total_days} of {total_days} - Complete! 🎉",
                            "todays_task": "Congratulations! You've completed your 90-day AI QA journey!",
                            "platform": "Achievement Unlocked",
                            "why_next": f"You've mastered AI testing skills for a {saved_role}",
                            "tomorrow_focus": "Build projects, contribute to open source, apply your skills!",
                            "resources": [],
                            "tasks_completed": len(tasks_completed),
                            "tasks_remaining": 0
                        })
                    }

                # Return today's task
                next_task = tasks[next_day - 1]
                tomorrow = "Review and practice"
                if next_day < len(tasks):
                    tomorrow = tasks[next_day]["task"]

                # Update progress
                progress["current_day"] = next_day
                progress["last_task_date"] = today
                progress["tasks_completed"] = tasks_completed

                with open(progress_file, 'w') as f:
                    json.dump(progress, f, indent=2)

                # Update curriculum with completed status
                curriculum["tasks"] = tasks
                with open(curriculum_file, 'w') as f:
                    json.dump(curriculum, f, indent=2)

                print(f"📌 Returning Day {next_day} task: {next_task['task']}")

                return {
                    "career_analysis": f"Day {next_day} of {total_days}",
                    "learning_path": json.dumps({
                        "day_number": next_day,
                        "total_days": total_days,
                        "progress_label": f"Day {next_day} of {total_days}",
                        "todays_task": next_task["task"],
                        "platform": next_task["platform"],
                        "why_next": next_task["why"],
                        "tomorrow_focus": tomorrow,
                        "resources": next_task.get("resources", []),
                        "tasks_completed": len(tasks_completed),
                        "tasks_remaining": total_days - next_day
                    })
                }

            # Fallback: Resume was provided but text extraction failed
            if resume_base64 and not resume_text:
                print("⚠️ Resume file provided but text extraction failed")
                return {
                    "career_analysis": None,
                    "learning_path": json.dumps({
                        "no_resume": True,
                        "message": "Could not read your resume. Please try a different PDF or DOCX file."
                    })
                }

            return {"career_analysis": None, "learning_path": None}
        except Exception as e:
            print(f"❌ Error in career_agent: {e}")
            import traceback
            traceback.print_exc()
            return {"career_analysis": None, "learning_path": None}
    
    def scheduler_agent(state: AgentState) -> AgentState:
        """Creates the final hour-by-hour schedule"""
        try:
            learning_suggestions = state.get('learning_suggestions') or ''
            health_suggestions = state.get('health_suggestions') or ''
            intake_analysis = state.get('intake_analysis') or ''

            # Get today's specific learning task from career agent
            learning_path = state.get('learning_path') or ''
            todays_learning_task = "Professional Development"  # Default fallback
            learning_platform = ""

            if learning_path:
                try:
                    path_data = json.loads(learning_path) if isinstance(learning_path, str) else learning_path
                    if path_data and not path_data.get("no_resume"):
                        todays_learning_task = path_data.get("todays_task", todays_learning_task)
                        learning_platform = path_data.get("platform", "")
                        print(f"📚 Scheduler using today's task: {todays_learning_task}")
                except:
                    pass

            # Build learning block description
            learning_block = todays_learning_task
            if learning_platform:
                learning_block = f"{todays_learning_task} ({learning_platform})"

            prompt = f"""You are the SCHEDULER AGENT. Create a complete hour-by-hour time-blocked schedule.

Wake Up Time: {state.get('wake_up_time', '')}
Sleep Time: {state.get('sleep_time', '')}
Finish Work Time: {state.get('finish_work_time', '')}
Meetings: {state.get('meetings', '')}
Personal Tasks: {state.get('personal_tasks', '')}
Health Suggestions: {health_suggestions}
Intake Analysis: {intake_analysis}
Learning Path Task: {learning_path}

Create a schedule that includes:
- All meetings
- Exercise slot (from health suggestions)
- Learning block (45-60 min): "{todays_learning_task}"
- Cooking time (30-45 minutes based on meal complexity)
- Personal tasks
- Wind down and sleep time

Use the exact task title from Learning Path Task for the learning time block in the schedule.
The learning activity MUST be: "{todays_learning_task}" - NOT generic text like "Learning Block" or "Professional Development".

Format as a JSON array of time blocks:
[
  {{
    "time": "HH:MM",
    "activity": "...",
    "emoji": "...",
    "type": "work|meeting|learning|exercise|cooking|personal|wind_down|sleep"
  }}
]

Include every hour from wake up to sleep."""
            
            messages = [
                SystemMessage(content="You are a scheduling expert that creates detailed time-blocked schedules."),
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
                
                schedule_data = json.loads(content)
            except:
                schedule_data = content
            
            # Return only the key we update
            return {"schedule": json.dumps(schedule_data) if isinstance(schedule_data, list) else schedule_data}
        except Exception as e:
            print(f"Error in scheduler_agent: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def supervisor_agent(state: AgentState) -> AgentState:
        """Orchestrates and combines all outputs into final result"""
        try:
            intake_analysis = state.get('intake_analysis') or ''
            learning_suggestions = state.get('learning_suggestions') or ''
            health_suggestions = state.get('health_suggestions') or ''
            career_analysis = state.get('career_analysis') or ''
            learning_path = state.get('learning_path') or ''
            schedule = state.get('schedule') or ''
            prompt = f"""You are the SUPERVISOR AGENT. Combine all agent outputs into a final, polished schedule.

Intake Analysis: {intake_analysis}
Learning Suggestions: {learning_suggestions}
Health Suggestions: {health_suggestions}
Career Analysis: {career_analysis}
Learning Path: {learning_path}
Schedule: {schedule}

Create a final output that includes:
1. A summary of the day
2. The complete schedule with all time blocks
3. Learning resources with details
4. Exercise recommendation
5. Learning path (if available from CAREER AGENT)
6. Any important notes

Format as JSON:
{{
  "summary": "...",
  "schedule": [...],
  "learning": [...],
  "exercise": {{...}},
  "learning_path": {{...}} or null,
  "notes": "..."
}}"""
            
            messages = [
                SystemMessage(content="You are a supervisor that combines and polishes outputs from multiple agents."),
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

                final_data = json.loads(content)
            except:
                # Fallback: try to parse individual components
                schedule_data = state.get('schedule', [])
                learning_data = state.get('learning_suggestions', [])
                health_data = state.get('health_suggestions', {})

                # Parse schedule if it's a string
                if isinstance(schedule_data, str):
                    try:
                        schedule_data = json.loads(schedule_data)
                    except:
                        schedule_data = []

                # Parse learning if it's a string
                if isinstance(learning_data, str):
                    try:
                        learning_data = json.loads(learning_data)
                    except:
                        learning_data = []

                # Parse exercise if it's a string
                if isinstance(health_data, str):
                    try:
                        health_data = json.loads(health_data)
                    except:
                        health_data = {}

                final_data = {
                    "summary": content if content else "Your personalized schedule is ready!",
                    "schedule": schedule_data,
                    "learning": learning_data,
                    "exercise": health_data,
                    "learning_path": None,
                    "notes": ""
                }

            # ALWAYS use learning_path from state directly (from career_agent)
            # This ensures the learning_path is never lost, regardless of LLM output
            learning_path_str = state.get('learning_path')
            if learning_path_str:
                try:
                    if isinstance(learning_path_str, str):
                        final_data["learning_path"] = json.loads(learning_path_str)
                    else:
                        final_data["learning_path"] = learning_path_str
                    print(f"✅ Supervisor: learning_path passed through from career_agent")
                except Exception as e:
                    print(f"⚠️ Supervisor: Failed to parse learning_path: {e}")
                    final_data["learning_path"] = None
            else:
                final_data["learning_path"] = None

            # Return only the key we update
            return {"final_output": final_data}
        except Exception as e:
            print(f"Error in supervisor_agent: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    # Build the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes (learning agent removed - career agent provides the daily learning task)
    workflow.add_node("intake", intake_agent)
    workflow.add_node("career", career_agent)
    workflow.add_node("health", health_agent)
    workflow.add_node("scheduler", scheduler_agent)
    workflow.add_node("supervisor", supervisor_agent)

    # Set entry point
    workflow.set_entry_point("intake")

    # Add edges - intake runs first, then career and health run in parallel
    workflow.add_edge("intake", "career")
    workflow.add_edge("intake", "health")

    # Scheduler waits for career and health to complete
    workflow.add_edge("career", "scheduler")
    workflow.add_edge("health", "scheduler")
    
    # Supervisor combines everything
    workflow.add_edge("scheduler", "supervisor")
    workflow.add_edge("supervisor", END)
    
    # Compile the graph
    try:
        app = workflow.compile()
        print("Graph compiled successfully")
        return app
    except Exception as e:
        print(f"Error compiling graph: {e}")
        import traceback
        traceback.print_exc()
        raise

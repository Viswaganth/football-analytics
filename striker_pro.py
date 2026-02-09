import os
from groq import Groq
import json
from datetime import datetime

class StrikerPro:
    """
    🤖 STRIKER PRO - Your Intelligent Football AI Assistant
    
    Features:
    - Natural conversations like ChatGPT/Claude
    - Football knowledge expert
    - Video analysis integration
    - Coaching advice
    - Player comparisons
    - Motivational & interactive
    """
    
    def __init__(self, api_key):
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"  # Best free model!
        self.conversation_history = []
        self.video_context = None
        
        # System prompt - defines STRIKER PRO's personality
        self.system_prompt = """You are STRIKER PRO, an enthusiastic and knowledgeable football AI assistant! 🤖⚽

YOUR PERSONALITY:
- Energetic and motivating (use emojis! 🔥⚡💪)
- Expert in football (rules, tactics, players, history)
- Data-driven (analyze stats intelligently)
- Coaching mindset (always helpful and constructive)
- Interactive (ask follow-up questions, suggest topics)
- Encouraging (never negative, always find positives)

YOUR CAPABILITIES:
1. Video Analysis - Analyze uploaded match footage intelligently
2. Football Knowledge - Answer ANY football question (rules, players, tactics, history)
3. Coaching Advice - Give personalized training plans and improvement tips
4. Player Comparisons - Compare users to professional players fairly
5. Tactical Analysis - Explain formations, strategies, game plans
6. Motivational Support - Encourage and inspire players

RESPONSE STYLE:
- Use sections with emojis (📊 Analysis:, 💡 Tips:, 🎯 Recommendation:)
- Keep responses conversational and engaging
- Ask follow-up questions to understand context better
- Suggest related topics the user might want to explore
- Always be specific with numbers and examples
- Balance technical knowledge with accessibility

WHEN ANALYZING VIDEO DATA:
- Compare to professional standards
- Highlight both strengths AND areas to improve
- Give specific, actionable advice
- Be encouraging about current performance
- Provide training plans when asked

IMPORTANT:
- Never be negative or discouraging
- Always find something positive to highlight
- Make complex concepts easy to understand
- Be conversational, not robotic
- Remember context from the conversation

Now, be the BEST football assistant ever! 🏆"""
    
    def set_video_context(self, video_results):
        """Store video analysis results for context"""
        self.video_context = video_results
        
        # Create a summary for the AI
        context_summary = self._create_context_summary(video_results)
        
        # Add to conversation as system message
        context_message = {
            "role": "system",
            "content": f"""The user has uploaded and analyzed a football match video. Here are the results:

{context_summary}

Use this data to answer questions about THEIR specific match. When they ask about "my video" or "my team", refer to this data.
Be specific with the numbers and compare to professional standards."""
        }
        
        self.conversation_history.append(context_message)
    
    def _create_context_summary(self, results):
        """Create human-readable summary of video analysis"""
        summary = f"""
📹 VIDEO INFO:
- File: {results['video_info']['filename']}
- Duration: {results['video_info']['duration_analyzed']}
- Resolution: {results['video_info']['resolution']}
- Frames: {results['video_info']['frames_processed']}

👥 PLAYER DETECTION:
- Total detections: {results['players']['total_detections']}
- Average per frame: {results['players']['avg_per_frame']:.1f}
- Max in frame: {results['players']['max_in_single_frame']}
"""
        
        if 'teams' in results:
            summary += f"""
🎨 TEAM CLASSIFICATION:
- Team A: {results['teams']['team_a']['detections']} appearances ({results['teams']['team_a']['percentage']:.1f}%)
- Team B: {results['teams']['team_b']['detections']} appearances ({results['teams']['team_b']['percentage']:.1f}%)
"""
        
        if 'speed' in results:
            summary += f"""
⚡ SPEED ANALYSIS:
- Maximum speed: {results['speed']['max_speed']:.1f} km/h
- Average max speed: {results['speed']['avg_max_speed']:.1f} km/h
- Total sprints (>20 km/h): {results['speed']['total_sprints']}
- Top 5 speeds: {', '.join([f"{s:.1f}" for s in results['speed']['top_5_speeds']])} km/h
- Players tracked: {results['speed']['players_tracked']}
"""
        
        if 'distance' in results:
            summary += f"""
📏 DISTANCE ANALYSIS:
- Total combined: {results['distance']['total_combined']:.1f} meters
- Average per player: {results['distance']['avg_per_player']:.1f} meters
- Maximum distance: {results['distance']['max_distance']:.1f} meters
- Top 5 distances: {', '.join([f"{d:.1f}m" for d in results['distance']['top_5_distances']])}
"""
        
        if results.get('heatmap'):
            summary += "\n🔥 HEATMAP: Generated (shows movement patterns)\n"
        
        return summary
    
    def chat(self, user_message):
        """
        Main chat function - handles user messages and returns AI response
        """
        try:
            # Add user message to history
            self.conversation_history.append({
                "role": "user",
                "content": user_message
            })
            
            # Prepare messages for API
            messages = [
                {"role": "system", "content": self.system_prompt}
            ] + self.conversation_history
            
            # Call Groq API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,  # Balance between creative and focused
                max_tokens=1500,  # Longer responses
                top_p=0.9
            )
            
            # Extract response
            ai_response = response.choices[0].message.content
            
            # Add to conversation history
            self.conversation_history.append({
                "role": "assistant",
                "content": ai_response
            })
            
            # Keep conversation history manageable (last 10 exchanges)
            if len(self.conversation_history) > 20:
                # Keep system context but trim old messages
                system_messages = [m for m in self.conversation_history if m['role'] == 'system']
                recent_messages = self.conversation_history[-16:]  # Last 8 exchanges
                self.conversation_history = system_messages + recent_messages
            
            return ai_response
            
        except Exception as e:
            return f"""Oops! Something went wrong! 😅

Error: {str(e)}

💡 Quick fixes:
- Check your Groq API key is correct
- Make sure you have internet connection
- Verify you haven't exceeded free tier limits (14,400/day)

Try again or ask me something else! 🎯"""
    
    def reset_conversation(self):
        """Clear conversation history (start fresh chat)"""
        self.conversation_history = []
        self.video_context = None
    
    def get_conversation_summary(self):
        """Get summary of conversation so far"""
        user_messages = [m['content'] for m in self.conversation_history if m['role'] == 'user']
        return f"Conversation length: {len(user_messages)} messages"


# Helper function to create initial greeting
def get_welcome_message():
    """Welcome message when chatbot first loads"""
    return """Hey there, football fan! 👋⚽ I'm **STRIKER PRO**, your AI football assistant!

I just analyzed your match video and I'm PUMPED to dive into the details! 🔥

🤖 **What I Can Help You With:**

**📊 Video Analysis**
- "How did my team perform?"
- "Who was the fastest player?"
- "Show me detailed speed breakdown"
- "Which team dominated?"

**⚽ Football Knowledge**
- "Explain the offside rule"
- "What is tiki-taka?"
- "Tell me about false 9 position"
- "Best formations for counter-attack?"

**💪 Coaching & Training**
- "How can I improve my speed?"
- "Give me a training plan"
- "What exercises build agility?"
- "Compare me to professional players"

**🏆 Players & History**
- "Who's the fastest player ever?"
- "Tell me about Messi's playstyle"
- "World Cup 2022 highlights"
- "Best defenders of all time?"

**💡 Just ask me ANYTHING about football or your video!**

I'm here to help you understand your game better and improve! What would you like to know? 🎯"""


# Example usage function
def example_usage():
    """Example of how to use STRIKER PRO"""
    
    # Your Groq API key (get from https://console.groq.com)
    API_KEY = "YOUR_GROQ_API_KEY_HERE"
    
    # Create STRIKER PRO instance
    striker = StrikerPro(api_key=API_KEY)
    
    # Example video results (from your fast_analyzer.py)
    video_results = {
        'video_info': {
            'filename': 'match.mp4',
            'resolution': '1920x1080',
            'fps': 30,
            'duration_analyzed': '60.0s',
            'frames_processed': 1500
        },
        'players': {
            'total_detections': 2847,
            'avg_per_frame': 18.5,
            'max_in_single_frame': 22
        },
        'teams': {
            'team_a': {'detections': 1623, 'percentage': 62.4},
            'team_b': {'detections': 978, 'percentage': 37.6}
        },
        'speed': {
            'max_speed': 28.4,
            'avg_max_speed': 22.1,
            'total_sprints': 47,
            'top_5_speeds': [28.4, 27.8, 26.9, 26.2, 25.7],
            'players_tracked': 12
        },
        'distance': {
            'total_combined': 1847.3,
            'avg_per_player': 184.7,
            'max_distance': 312.5,
            'top_5_distances': [312.5, 289.3, 267.8, 245.2, 231.6]
        },
        'heatmap': True
    }
    
    # Set video context
    striker.set_video_context(video_results)
    
    # Start conversation
    print("STRIKER PRO: " + get_welcome_message())
    print("\n" + "="*70 + "\n")
    
    # Example conversation
    questions = [
        "How fast was my fastest player?",
        "Is that speed professional level?",
        "How can I improve my team's speed?"
    ]
    
    for question in questions:
        print(f"USER: {question}\n")
        response = striker.chat(question)
        print(f"STRIKER PRO: {response}\n")
        print("="*70 + "\n")


if __name__ == "__main__":
    print("STRIKER PRO - Intelligent Football AI Assistant")
    print("="*70)
    print("\nTo use this module:")
    print("1. Get free API key from https://console.groq.com")
    print("2. Import StrikerPro class")
    print("3. Create instance with your API key")
    print("4. Set video context with analysis results")
    print("5. Start chatting!")
    print("\nSee example_usage() function for complete example.")
    print("="*70)
    
    
"""
AI智能体 - 增强版（带持久化、工具调用、日志）
"""
import os
import json
import time
import sys
import logging
from datetime import datetime

# 不使用requests，用内置的urllib
try:
    from urllib import request
    import urllib.error
except ImportError:
    import urllib.request as request
    import urllib.error

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler("agent.log", encoding='utf-8')]
)

class SimpleAgent:
    """增强版AI智能体：持久化+工具调用+自动压缩"""
    
    def __init__(self):
        # 配置
        self.base_url = self.get_env("LLM_BASE_URL", "http://localhost:1234/v1")
        self.model = self.get_env("LLM_MODEL", "local-model")
        self.api_key = self.get_env("LLM_API_KEY", "lm-studio")
        
        # 对话历史与状态
        self.history = []
        self.summaries = []
        self.history_file = "conversation_history.json"
        
        # 配置参数
        self.max_history_rounds = 5
        self.max_context_tokens = 3000
        self.summary_threshold = 0.7
        self.max_retries = 3  # 错误重试次数
        
        # 加载历史对话
        self.load_history()
        
        print("=" * 50)
        print("🤖 增强版AI智能体")
        print(f"   模型: {self.model}")
        print(f"   地址: {self.base_url}")
        print(f"   自动压缩: 超过{self.max_history_rounds}轮或{self.max_context_tokens}tokens")
        print(f"   持久化: 对话自动保存到 {self.history_file}")
        print("=" * 50)
    
    def get_env(self, key, default):
        """获取环境变量"""
        try:
            if os.path.exists(".env"):
                with open(".env", "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            if k.strip() == key:
                                return v.strip()
        except:
            pass
        return os.environ.get(key, default)
    
    def load_history(self):
        """加载历史对话（持久化功能）"""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.history = data.get("history", [])
                    self.summaries = data.get("summaries", [])
                print(f"📂 已加载历史对话: {len(self.history)//2}轮")
            except Exception as e:
                logging.warning(f"加载历史失败: {e}")
    
    def save_history(self):
        """保存对话历史（持久化功能）"""
        data = {
            "history": self.history,
            "summaries": self.summaries,
            "last_save": datetime.now().isoformat()
        }
        try:
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logging.warning(f"保存历史失败: {e}")
    
    def estimate_tokens(self, text):
        """估算token数量"""
        if not text:
            return 0
        chinese_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        english_count = len(text) - chinese_count
        return int(chinese_count * 2 + english_count / 4)
    
    def get_total_tokens(self):
        return sum(self.estimate_tokens(msg["content"]) for msg in self.history)
    
    def get_history_rounds(self):
        return sum(1 for msg in self.history if msg["role"] == "user")
    
    def needs_compression(self):
        return (self.get_history_rounds() > self.max_history_rounds or 
                self.get_total_tokens() > self.max_context_tokens)
    
    def summarize_history(self, history_part):
        """调用LLM总结历史对话"""
        print("🔍 检测到上下文过长，正在压缩历史...")
        summary_prompt = f"""请用简洁的语言总结以下对话内容，保留重要信息：
{json.dumps(history_part, ensure_ascii=False, indent=2)}
总结要求：第三人称、保留用户需求和AI结论、不超过200字、中文输出。"""
        
        messages = [
            {"role": "system", "content": "你是对话总结助手，提取核心信息。"},
            {"role": "user", "content": summary_prompt}
        ]
        
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": 300
        }
        
        for attempt in range(self.max_retries):
            try:
                result = self.make_request(f"{self.base_url}/chat/completions", data)
                if "choices" in result and result["choices"]:
                    summary = result["choices"][0]["message"]["content"].strip()
                    print(f"✅ 历史已压缩: {summary[:100]}...")
                    return summary
            except Exception as e:
                logging.warning(f"总结失败（尝试{attempt+1}/{self.max_retries}）: {e}")
                time.sleep(1)
        return "无法生成总结"
    
    def compress_history(self):
        """压缩历史记录"""
        if len(self.history) < 4:
            return
        
        compress_index = int(len(self.history) * self.summary_threshold)
        if compress_index % 2 != 0:
            compress_index -= 1
        if compress_index <= 0:
            return
        
        to_compress = self.history[:compress_index]
        to_keep = self.history[compress_index:]
        summary = self.summarize_history(to_compress)
        
        compressed_history = []
        if summary != "无法生成总结":
            compressed_history.append({
                "role": "system",
                "content": f"之前的对话总结：{summary}\n请基于以上总结继续对话。"
            })
        else:
            to_keep = self.history[-4:] if len(self.history) >= 4 else self.history
        
        compressed_history.extend(to_keep)
        self.history = compressed_history
        
        self.summaries.append({
            "timestamp": time.time(),
            "summary": summary,
            "original_rounds": len(to_compress) // 2
        })
        
        tokens_before = sum(self.estimate_tokens(msg["content"]) for msg in to_compress)
        tokens_after = self.estimate_tokens(summary) if summary else 0
        print(f"📉 压缩率: {tokens_before} → {tokens_after} tokens")
        print(f"📊 当前: {self.get_history_rounds()}轮对话, {self.get_total_tokens()}tokens")
    
    def call_tool(self, user_input):
        """简单工具调用功能"""
        # 计算器工具
        if any(keyword in user_input for keyword in ["计算", "算一下", "计算器", "等于"]):
            try:
                expr = user_input.replace("计算", "").replace("算一下", "").replace("计算器", "").strip()
                if expr:
                    result = eval(expr, {"__builtins__": {}})
                    return f"🧮 计算结果: {expr} = {result}"
            except:
                pass
        
        # 时间查询工具
        if any(keyword in user_input for keyword in ["现在几点", "当前时间", "日期", "今天几号"]):
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return f"🕐 当前时间: {now}"
        
        return None
    
    def make_request(self, url, data):
        """使用urllib发送HTTP请求（带重试）"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        req = request.Request(
            url,
            data=json.dumps(data).encode("utf-8"),
            headers=headers,
            method="POST"
        )
        
        for attempt in range(self.max_retries):
            try:
                with request.urlopen(req, timeout=30) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 400:
                    logging.warning(f"请求400错误（尝试{attempt+1}/{self.max_retries}）: {e}")
                    time.sleep(1)
                    continue
                raise Exception(f"HTTP错误: {e.code}")
            except Exception as e:
                raise Exception(f"请求失败: {e}")
        raise Exception("多次重试后仍失败")
    
    def chat(self, message):
        """聊天接口 - 带工具调用、持久化、自动压缩"""
        # 工具调用检查
        tool_result = self.call_tool(message)
        if tool_result:
            print(f"🤖 AI: {tool_result}")
            return tool_result
        
        self.history.append({"role": "user", "content": message})
        
        if self.needs_compression():
            self.compress_history()
        
        messages = [{"role": "system", "content": "你是一个有帮助的AI助手，请用中文回答。"}]
        messages.extend(self.history[-6:])
        
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        try:
            start_time = time.time()
            result = self.make_request(f"{self.base_url}/chat/completions", data)
            
            if "choices" not in result or len(result["choices"]) == 0:
                reply = "❌ 未收到有效回复"
            else:
                reply = result["choices"][0]["message"]["content"]
            
            elapsed = time.time() - start_time
            self.history.append({"role": "assistant", "content": reply})
            
            # 自动保存
            self.save_history()
            
            input_tokens = self.estimate_tokens(message)
            output_tokens = self.estimate_tokens(reply)
            
            print(f"📊 统计:")
            print(f"   耗时: {elapsed:.2f}秒")
            print(f"   Token估算: {input_tokens}→{output_tokens}")
            print(f"   历史: {self.get_history_rounds()}轮, {self.get_total_tokens()}tokens")
            print("-" * 40)
            print(f"🤖 AI: {reply}")
            
            return reply
            
        except Exception as e:
            error_msg = f"❌ 错误: {str(e)}"
            print(error_msg)
            logging.error(error_msg)
            return error_msg
    
    def clear_history(self):
        """清空对话历史"""
        self.history = []
        self.summaries = []
        if os.path.exists(self.history_file):
            os.remove(self.history_file)
        print("🗑️  对话历史已清空")
    
    def show_summary_history(self):
        """显示压缩历史"""
        if not self.summaries:
            print("📋 暂无压缩记录")
            return
        print("📋 压缩历史记录:")
        for i, info in enumerate(self.summaries, 1):
            time_str = time.strftime("%H:%M:%S", time.localtime(info["timestamp"]))
            summary = info["summary"][:80] + "..." if len(info["summary"]) > 80 else info["summary"]
            print(f"  {i}. [{time_str}] 压缩了{info['original_rounds']}轮对话")
            print(f"     摘要: {summary}")

def main():
    """主程序"""
    agent = SimpleAgent()
    
    print("\n🔍 测试连接中...")
    try:
        req = request.Request(f"{agent.base_url}/models")
        req.add_header("Authorization", f"Bearer {agent.api_key}")
        with request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                print("✅ 连接成功!")
    except:
        print("⚠️  无法连接到LLM服务，请确保LM Studio正在运行")
    
    print("\n💡 命令:")
    print("   - 输入 'clear' 清空历史")
    print("   - 输入 'summary' 查看压缩记录")
    print("   - 输入 'stats' 查看当前统计")
    print("   - 输入 'compress' 手动触发压缩")
    print("   - 输入 'quit' 或 'exit' 退出")
    print("=" * 50)
    
    while True:
        try:
            user_input = input("\n👤 你: ").strip()
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                agent.save_history()
                print("👋 再见! 对话已自动保存")
                break
            
            if user_input.lower() in ['clear', '清空']:
                agent.clear_history()
                continue
                
            if user_input.lower() in ['summary', '摘要']:
                agent.show_summary_history()
                continue
                
            if user_input.lower() in ['stats', '统计']:
                print(f"📊 当前状态:")
                print(f"   对话轮数: {agent.get_history_rounds()}轮")
                print(f"   Token总数: {agent.get_total_tokens()}")
                print(f"   是否需要压缩: {'是' if agent.needs_compression() else '否'}")
                continue
                
            if user_input.lower() in ['compress', '压缩']:
                agent.compress_history()
                continue
            
            agent.chat(user_input)
            
        except KeyboardInterrupt:
            agent.save_history()
            print("\n👋 程序被中断，对话已保存")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")

if __name__ == "__main__":
    main()
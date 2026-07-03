"""
==========================================================
  揭秘事件循环：手写一个迷你 Event Loop
  
  运行方式：python src/test/event_loop_demo.py
==========================================================

这个文件不使用任何 asyncio 库，纯手工用 Python 的基础语法（yield）
来模拟事件循环是如何管理多个任务的。

你会看到：
1. 任务是如何“让出”控制权的。
2. 事件循环是怎么“轮询”任务的。
"""

import time
from typing import Any

# ============================================================
# 1. 模拟协程 (Coroutine)
# ============================================================
# 在 Python 早期，异步是用生成器 (yield) 实现的。
# yield 的特点是：函数执行到 yield 会暂停，并把控制权还给调用者。

def my_async_api_call(task_name: str, wait_seconds: float):
    """模拟一个耗时的 API 调用"""
    print(f"[{task_name}] 开始请求 API...")
    start_time = time.time()
    
    # 只要时间没到，就一直 yield（让出控制权）
    while time.time() - start_time < wait_seconds:
        yield "WAITING"
        
    print(f"[{task_name}] 收到 API 响应！")
    yield "DONE"


# ============================================================
# 2. 模拟事件循环 (Event Loop)
# ============================================================
# 这就是 asyncio.run() 底层大概在做的事情

class MiniEventLoop:
    def __init__(self):
        # 用一个列表来保存所有正在运行的“任务”
        self.tasks = []
        
    def add_task(self, coroutine):
        """把任务加到循环里（相当于 asyncio.create_task）"""
        self.tasks.append(coroutine)
        
    def run_until_complete(self):
        """启动事件循环（相当于 asyncio.run）"""
        print("\n▶️  事件循环启动！")
        
        loop_count = 0
        
        # 只要还有任务没完成，就一直死循环
        while self.tasks:
            loop_count += 1
            print(f"\n--- 第 {loop_count} 轮事件循环 ---")
            
            # 遍历所有任务，给它们一次执行的机会
            for task in list(self.tasks): # 用 list() 复制一份，因为我们要在循环里删除已完成的任务
                try:
                    # next() 会让任务执行，直到遇到 yield
                    status = next(task)
                    
                    if status == "WAITING":
                        # 任务还没好，跳过，去问下一个任务
                        print(f"  检查任务: 还在等待...")
                    elif status == "DONE":
                        # 任务完成了，从事件循环里移除
                        print(f"  检查任务: 完成！从循环中移除。")
                        self.tasks.remove(task)
                        
                except StopIteration:
                    # 生成器执行完毕
                    self.tasks.remove(task)
                    
            # 为了防止控制台输出太快看不清，稍微睡一小下（真实系统也会有 epoll/select 等待机制）
            time.sleep(0.5)
            
        print("\n⏹️  所有任务完成，事件循环结束！")


# ============================================================
# 3. 运行测试
# ============================================================

def main():
    print("创建 3 个耗时任务，放入我们手写的事件循环中...\n")
    
    # 创建 3 个生成器（模拟 3 个异步任务）
    # 任务 A 需要 1 秒，任务 B 需要 2 秒，任务 C 需要 1.5 秒
    task_a = my_async_api_call("任务 A (1.0s)", 1.0)
    task_b = my_async_api_call("任务 B (2.0s)", 2.0)
    task_c = my_async_api_call("任务 C (1.5s)", 1.5)
    
    # 创建事件循环
    loop = MiniEventLoop()
    
    # 把任务注册到循环里
    loop.add_task(task_a)
    loop.add_task(task_b)
    loop.add_task(task_c)
    
    # 跑起来！
    loop.run_until_complete()

if __name__ == "__main__":
    main()

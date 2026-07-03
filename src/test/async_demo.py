"""
==========================================================
  异步编程 (async/await) 直觉教学
  
  运行方式：python src/test/async_demo.py
==========================================================

核心问题：为什么项目里到处都是 async / await？

一句话回答：
  因为调用 LLM API 要等好几秒，async 让程序在「等 API 返回」的同时
  去做别的事情（比如同时调第二个 API），而不是傻等。

下面用 4 个递进的例子帮你建立直觉。
"""

import asyncio
import time


# ============================================================
# 辅助函数：模拟一个「需要等待」的操作（比如调用 LLM API）
# ============================================================

def sync_llm_call(question: str, delay: float = 2.0) -> str:
    """
    【同步版】模拟 LLM API 调用。
    time.sleep() 会让整个程序卡住，什么都不能做。
    """
    print(f"  [同步] 正在调用 LLM: '{question}' ...")
    time.sleep(delay)  # 假装等 API 返回
    return f"'{question}' 的回答（等了 {delay} 秒）"


async def async_llm_call(question: str, delay: float = 2.0) -> str:
    """
    【异步版】模拟 LLM API 调用。
    asyncio.sleep() 会「让出控制权」——程序可以趁机去做别的事。
    """
    print(f"  [异步] 正在调用 LLM: '{question}' ...")
    await asyncio.sleep(delay)  # 让出控制权，等的同时别人可以跑
    return f"'{question}' 的回答（等了 {delay} 秒）"


# ============================================================
# 例子 1：同步串行 —— 一个一个排队等
# ============================================================

def example_1_sync_serial():
    """
    想象你在咖啡店排队：
    - 你点了第一杯，站在柜台等做好
    - 做好了，再点第二杯，继续等
    - 做好了，再点第三杯……

    结论：3 个任务各 2 秒 → 总共等 6 秒。
    """
    print("\n" + "=" * 60)
    print("例子 1：同步串行 —— 排队等，一个做完才做下一个")
    print("=" * 60)

    start = time.time()

    r1 = sync_llm_call("Agent架构怎么选")
    r2 = sync_llm_call("RAG检索质量怎么提升")
    r3 = sync_llm_call("记忆系统怎么设计")

    elapsed = time.time() - start
    print(f"\n  结果: {r1}")
    print(f"  结果: {r2}")
    print(f"  结果: {r3}")
    print(f"\n  ⏱ 总耗时: {elapsed:.1f} 秒（3 × 2 = 6 秒，一个一个等）")


# ============================================================
# 例子 2：异步串行（用了 async 但没并发）
# ============================================================

async def example_2_async_serial():
    """
    你在咖啡店排队，但用了 async：
    - 你「await 第一杯」—— 还是在等
    - 做好了，「await 第二杯」—— 继续等
    - 做好了，「await 第三杯」……

    结论：还是 6 秒！
    
    ❗ 重点：仅仅写 async/await 不会自动变快。
    如果你一个 await 完了再 await 下一个，跟同步没区别。
    """
    print("\n" + "=" * 60)
    print("例子 2：异步串行 —— 有 async 但还是一个个等")
    print("=" * 60)

    start = time.time()

    r1 = await async_llm_call("Agent架构怎么选")
    r2 = await async_llm_call("RAG检索质量怎么提升")
    r3 = await async_llm_call("记忆系统怎么设计")

    elapsed = time.time() - start
    print(f"\n  结果: {r1}")
    print(f"  结果: {r2}")
    print(f"  结果: {r3}")
    print(f"\n  ⏱ 总耗时: {elapsed:.1f} 秒（还是 6 秒，跟同步一样！）")
    print("  💡 教训：async 不是魔法，一个个 await 仍然是串行。")


# ============================================================
# 例子 3：异步并发 —— async 真正发威的场景
# ============================================================

async def example_3_async_concurrent():
    """
    你在咖啡店，但这次聪明了：
    - 同时下 3 个订单
    - 3 杯咖啡同时在做
    - 最慢的那杯做好了，全部就绑好了

    结论：3 个任务各 2 秒 → 总共只等 ~2 秒！

    这就是 asyncio.gather() 的威力：
    它让多个「等待型」任务同时进行。
    """
    print("\n" + "=" * 60)
    print("例子 3：异步并发 —— 同时下单，一起等！🚀")
    print("=" * 60)

    start = time.time()

    # gather() = 同时启动这 3 个异步任务，等它们全部完成
    r1, r2, r3 = await asyncio.gather(
        async_llm_call("Agent架构怎么选"),
        async_llm_call("RAG检索质量怎么提升"),
        async_llm_call("记忆系统怎么设计"),
    )

    elapsed = time.time() - start
    print(f"\n  结果: {r1}")
    print(f"  结果: {r2}")
    print(f"  结果: {r3}")
    print(f"\n  ⏱ 总耗时: {elapsed:.1f} 秒（3 个 2 秒任务并发 → 只等 2 秒！）")
    print("  🎯 这就是项目用 async 的核心原因！")


# ============================================================
# 例子 4：模拟真实项目场景 —— 诊断流水线
# ============================================================

async def example_4_real_world_pipeline():
    """
    模拟项目中 DiagnoseTranscriptSkill 的真实场景：

    步骤 1：拆分 Q&A（必须先做完）
    步骤 2：对每道题「同时」做知识库检索 + 内容诊断
    步骤 3：等所有题做完后，生成报告

    这就是项目里 async 的典型用法：
    - 有些步骤必须串行（拆题 → 诊断 → 报告）
    - 但每道题之间可以并发
    """
    print("\n" + "=" * 60)
    print("例子 4：真实场景 —— 面试诊断流水线")
    print("=" * 60)

    start = time.time()

    # Step 1: 拆题（必须先完成，后面才能逐题诊断）
    print("\n  📋 Step 1: 拆分面试文字稿...")
    await asyncio.sleep(1)  # 模拟 LLM 拆题
    questions = ["Q1: Agent架构", "Q2: RAG检索", "Q3: 记忆系统"]
    print(f"  ✅ 拆出 {len(questions)} 道题")

    # Step 2: 逐题诊断（注意项目里是串行的，但这里展示两种方式）
    print("\n  🔍 Step 2: 逐题诊断...")

    async def diagnose_one_question(q: str, index: int) -> dict:
        """模拟：检索知识库 + LLM 内容诊断"""
        # 知识库检索（~0.5 秒）
        await asyncio.sleep(0.5)
        print(f"    [{index}] 知识库检索完成: {q}")

        # LLM 内容诊断（~1.5 秒）
        await asyncio.sleep(1.5)
        print(f"    [{index}] 内容诊断完成: {q}")

        return {"question": q, "score": 70 + index * 5}

    # 方式 A：串行诊断（项目当前的做法）
    # 原因：每道题的诊断结果需要依次展示给用户，且 LLM 有限流
    serial_start = time.time()
    results_serial = []
    for i, q in enumerate(questions, 1):
        result = await diagnose_one_question(q, i)
        results_serial.append(result)
    serial_time = time.time() - serial_start
    print(f"\n  ⏱ 串行诊断 3 道题: {serial_time:.1f} 秒")

    # 方式 B：并发诊断（如果不需要按顺序展示，可以更快）
    concurrent_start = time.time()
    results_concurrent = await asyncio.gather(
        diagnose_one_question("Q1: Agent架构", 1),
        diagnose_one_question("Q2: RAG检索", 2),
        diagnose_one_question("Q3: 记忆系统", 3),
    )
    concurrent_time = time.time() - concurrent_start
    print(f"\n  ⏱ 并发诊断 3 道题: {concurrent_time:.1f} 秒")

    # Step 3: 生成报告
    print("\n  📊 Step 3: 生成综合报告...")
    await asyncio.sleep(1)
    print("  ✅ 报告生成完成！")

    elapsed = time.time() - start
    print(f"\n  ⏱ 流水线总耗时: {elapsed:.1f} 秒")
    print(f"\n  💡 关键洞察:")
    print(f"     串行诊断 3 题: {serial_time:.1f} 秒 (2.0 × 3 = 6.0)")
    print(f"     并发诊断 3 题: {concurrent_time:.1f} 秒 (只等最慢的 2.0)")
    print(f"     项目选择串行，是因为需要限流和按序展示进度。")


# ============================================================
# 知识总结
# ============================================================

def print_summary():
    print("\n" + "=" * 60)
    print("📚 核心概念总结")
    print("=" * 60)
    print("""
    1. async def —— 声明一个「异步函数」
       - 调用它不会立刻执行，而是返回一个「协程」(coroutine)
       - 必须用 await 或 asyncio.gather() 来真正运行它

    2. await —— 「等这个操作完成」
       - 但在等的过程中，会「让出控制权」给事件循环
       - 事件循环可以趁机去执行其他已就绪的协程

    3. asyncio.gather() —— 「同时运行多个协程」
       - 这是 async 变快的关键武器
       - 适合「多个独立的等待型任务」（如同时调多个 API）

    4. asyncio.run() —— 「启动事件循环」
       - 只在最顶层调用一次（比如 main.py）
       - 整个 async 世界的入口

    ┌──────────────────────────────────────────────┐
    │         为什么项目用 async？                    │
    │                                              │
    │  LLM API 调用 = 典型的 IO 密集型操作           │
    │  每次调用要等 1-10 秒网络响应                   │
    │  这段时间 CPU 完全空闲                         │
    │                                              │
    │  同步: 等 API₁ → 等 API₂ → 等 API₃ = 6 秒     │
    │  异步: 同时等 API₁₂₃          = 2 秒          │
    │                                              │
    │  注意：async 对「CPU 密集型」任务没用！          │
    │  比如大量数学计算，async 帮不上忙。              │
    │  async 只对「等待」有用（网络请求/文件读写）。    │
    └──────────────────────────────────────────────┘
    """)


# ============================================================
# 主入口
# ============================================================

async def async_main():
    """运行例子 2、3、4（它们自身是 async 函数）"""
    await example_2_async_serial()
    await example_3_async_concurrent()
    await example_4_real_world_pipeline()


def main():
    print("🎓 异步编程 (async/await) 互动教学")
    print("   目标：理解项目中为什么到处是 async")

    # 例子 1 是纯同步的，直接调用
    example_1_sync_serial()

    # 例子 2/3/4 是 async 的，需要通过 asyncio.run() 启动
    asyncio.run(async_main())

    # 总结
    print_summary()


if __name__ == "__main__":
    main()

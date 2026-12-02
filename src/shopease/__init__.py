"""ShopEasy, a demo store's customer-support bots, built with LangChain.

  - config.py : the one place the LLM vendor and model are chosen
  - data/     : the demo orders and policies, the only copy of them
  - tools/    : every tool the bots call
  - agents/   : the bots under evaluation

Run a bot on its own as a module:

    python -m shopease.agents.instrumented
"""

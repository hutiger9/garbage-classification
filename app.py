"""
Hugging Face Spaces 入口文件
自动加载 webui.py 中的 Gradio demo
"""

from webui import demo

# Gradio SDK 会自动调用 demo.launch()
# 这里只需导出 demo 对象即可

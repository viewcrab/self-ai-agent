"""RAG 服务（自 learnai/app.py 合并）。

- documents.py  文档知识库：解析 / 切分 / 向量化 / 写入与检索 Milvus
- images.py     图片知识库：SQLite 元数据 + 文件存储 + CLIP 以图搜图 / 文字搜图
- milvus.py     Milvus Lite 客户端与三个集合（documents / image_vectors / image_captions）
- embeddings.py 向量模型单例（多语言 MiniLM + CLIP）
- captions.py   图片描述（直接调用 DeepSeek 看图模型）

所有重依赖（pymilvus / sentence-transformers / torch / pypdf / python-docx /
Pillow）都是函数内懒加载：没装也不影响 AI 对话与账单识别启动。
"""

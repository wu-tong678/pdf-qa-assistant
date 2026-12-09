import streamlit as st
from services.rag import ask
from services.llm import init_llm
from services.pdf import process_pdf
from database.repository import save_qa_history, get_qa_history, clear_qa_history

st.title("📚 PDF智能问答助手")

# ==================== 界面部分 ====================

# 初始化大模型
with st.spinner("初始化模型中..."):
    llm = init_llm()

# 【关键修改 1】把所有变量先定义好，清除 PyCharm 的未解析报错
uploaded_file = None
status_placeholder = st.empty()

# 侧边栏：文件上传
with st.sidebar:
    st.header("📄 1. 上传PDF文档")
    uploaded_file = st.file_uploader("选择PDF文件", type=["pdf"])

    st.divider()
    st.header("⚙️ 2. 问答设置")
    k_value = st.slider("检索文档块数量（k值）", 1, 5, 3,
                        help="数值越大，检索到的相关内容越多，但回答可能更冗长")

    st.divider()
    st.header("📖 3. 使用说明")
    st.markdown("""
    1. 上传PDF文件
    2. 等待系统处理（首次需要向量化）
    3. 输入问题
    4. 点击提交
    """)

# 主区域：问答界面
st.subheader("💬 提问")

# 初始化 session_state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "document_id" not in st.session_state:
    st.session_state.document_id = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# 【关键修改 2】处理PDF上传逻辑，使用提前定义好的 uploaded_file
if uploaded_file is not None:
    file_content = uploaded_file.getvalue()
    current_hash = str(hash(file_content)) # 简单哈希，用于前端的 session 比较

    # 如果还没有处理，或者文件内容变了，才重新处理
    if not st.session_state.pdf_processed or st.session_state.get("last_file_hash") != current_hash:
        with st.spinner(f"正在处理PDF：{uploaded_file.name}..."):
            try:
                vectorstore, chunk_count, document_id = process_pdf(
                    file_content,
                    uploaded_file.name
                )
                st.session_state.vectorstore = vectorstore
                st.session_state.document_id = document_id
                st.session_state.messages = get_qa_history(document_id)
                st.session_state.pdf_processed = True
                st.session_state.last_file_hash = current_hash # 记录内容哈希
                status_placeholder.success(f"✅ 已加载PDF：{uploaded_file.name}（共{chunk_count}个文本块）")
            except Exception as e:
                status_placeholder.error(f"❌ 处理PDF失败：{str(e)}")
                st.session_state.pdf_processed = False
                # 清理状态，避免残留
                st.session_state.vectorstore = None
                st.session_state.document_id = None
else:
    if st.session_state.pdf_processed:
        st.session_state.pdf_processed = False
        st.session_state.vectorstore = None
        st.session_state.document_id = None
        st.session_state.messages = []
        if "last_file_hash" in st.session_state:
            del st.session_state.last_file_hash
        status_placeholder.info("📌 请上传PDF文件开始问答")

question = st.text_input("输入你的问题：", disabled=not st.session_state.pdf_processed)

if st.button("提交问题", disabled=not st.session_state.pdf_processed):
    if question:
        with st.spinner("AI思考中..."):
            answer, _ = ask(st.session_state.vectorstore, llm, question, k=k_value)

        # 显示回答
        st.success("回答：")
        st.write(answer)
        save_qa_history(
            st.session_state.document_id,
            question,
            answer
        )

        # 保存到历史记录
        st.session_state.messages.append({
            "question": question,
            "answer": answer
        })
    else:
        st.warning("请输入问题")

# 显示历史记录
if st.session_state.messages:
    st.divider()
    st.subheader("📝 历史记录")

    # 反向显示，最新的在上面
    for i, msg in enumerate(reversed(st.session_state.messages)):
        with st.container():
            st.write(f"**问：** {msg['question']}")
            st.write(f"**答：** {msg['answer']}")
        if i < len(st.session_state.messages) - 1:
            st.divider()

# 清空历史按钮
if st.session_state.messages:
    if st.button("清空历史记录"):
        clear_qa_history(st.session_state.document_id)
        st.session_state.messages = []
        st.rerun()
import hashlib

from elasticsearch import Elasticsearch, RequestError


def connect_es(host="localhost", port=9200, username=None, password=None):
    """连接到Elasticsearch"""
    try:
        # 构建连接参数
        es_params = {"host": host, "port": port}
        if username and password:
            es = Elasticsearch(
                [f"http://{host}:{port}"],
                basic_auth=(username, password)
            )
        else:
            es = Elasticsearch([es_params])

        if es.ping():
            print("成功连接到Elasticsearch")
            return es
        else:
            print("无法连接到Elasticsearch")
            return None
    except ConnectionError as e:
        print(f"连接错误: {e}")
        return None


def create_index_if_not_exists(es, index_name):
    """创建索引（如果不存在）"""
    try:
        if not es.indices.exists(index=index_name):
            # 定义基本的文本类型映射
            mapping = {
                "mappings": {
                    "properties": {
                        "filename": {"type": "keyword"},  # 文件名，精确匹配
                        "page": {"type": "keyword"},  # 页码，精确匹配
                        "content": {"type": "text"},  # 文档内容，可分词搜索
                    }
                }
            }
            es.indices.create(index=index_name, body=mapping)
            print(f"✅ 索引 '{index_name}' 创建成功")
        else:
            print(f"ℹ️ 索引 '{index_name}' 已存在")
    except RequestError as e:
        print(f"❌ 创建索引错误: {str(e)}")


def import_document(es, index_name, file_name, page, content):
    """导入单个文档到Elasticsearch"""
    doc = {
        "filename": file_name,
        "page": page,
        "content": content
    }
    id = generate_id_from_filename_and_page(file_name, page)
    try:
        # 导入文档（使用文件路径的哈希作为ID，避免重复导入）
        response = es.index(index=index_name, id=id, body=doc)
        if response['result'] in ['created', 'updated']:
            print(f"✅ 导入成功: {file_name} (page: {page})")
            return True
        else:
            print(f"❌ 导入失败: {file_name}")
            return False
    except Exception as e:
        print(f"❌ 导入错误 {file_name}: {str(e)}")
        return False


def search_exact_string(es, index_name, field, target_string):
    """
    精确搜索特定字符串（适用于keyword类型字段）
    完全匹配整个字符串，不进行分词
    """
    if not es or not index_name or not field or not target_string:
        print("参数不完整，无法执行搜索")
        return None

    query = {
        "query": {
            "term": {  # term查询用于精确匹配
                field: target_string
            }
        },
        "size": 20,  # 返回最多20条结果
        "_source": ["filename", "page", "content"]  # 指定返回的字段
    }

    try:
        response = es.search(index=index_name, body=query)
        return response['hits']
    except Exception as e:
        print(f"精确搜索出错: {str(e)}")
        return None


def search_full_text(es, index_name, field, target_string, highlight=True):
    """
    全文搜索特定字符串（适用于text类型字段）
    会对字符串进行分词，匹配包含关键词的文档
    """
    if not es or not index_name or not field or not target_string:
        print("参数不完整，无法执行搜索")
        return None

    query_body = {
        "query": {
            "match_phrase": {  # match查询用于全文搜索（会分词）
                field: target_string
            }
        },
        "size": 20,
        "_source": ["filename", "page", "content"]
    }

    try:
        response = es.search(index=index_name, body=query_body)
        return response['hits']
    except Exception as e:
        print(f"全文搜索出错: {str(e)}")
        return None


def generate_id_from_filename_and_page(filename, page):
    """
    根据文件名和页码生成唯一的文档ID

    参数:
        filename (str): 文件名（含路径或不含路径均可）
        page (int): 页码（确保为整数）

    返回:
        str: 生成的唯一ID（32位MD5哈希值）
    """
    # 确保页码是整数（避免字符串"1"和整数1生成不同ID）
    try:
        page_int = int(page)
    except (ValueError, TypeError):
        raise ValueError("页码必须是有效的整数")

    # 组合文件名和页码为字符串（使用特殊分隔符避免歧义）
    # 例如："report.pdf|5" 与 "report.pdf|50" 不会冲突
    combined = f"{filename}|{page_int}"

    # 使用MD5哈希生成32位唯一ID（哈希算法确保固定长度和唯一性）
    hash_object = hashlib.md5(combined.encode('utf-8'))
    document_id = hash_object.hexdigest()

    return document_id


def delete_all_documents_by_query(es, index_name):
    """
    方法1: 使用delete_by_query删除所有文档（保留索引结构）
    适合需要保留索引映射(mapping)和设置的场景
    """
    try:
        # 匹配所有文档的查询
        query = {"query": {"match_all": {}}}

        # 执行删除
        response = es.delete_by_query(
            index=index_name,
            body=query,
            wait_for_completion=True  # 等待删除完成
        )

        print(f"✅ 删除完成 - 成功删除 {response['deleted']} 条文档")
        return response['deleted']
    except RequestError as e:
        if "index_not_found_exception" in str(e):
            print(f"❌ 索引 '{index_name}' 不存在")
        else:
            print(f"❌ 删除失败: {str(e)}")
        return 0
    except Exception as e:
        print(f"❌ 发生错误: {str(e)}")
        return 0


def get_document_by_filename_and_page(es, index_name, filename, page):
    """
    通过文件名和页码直接获取文档
    """
    doc_id = generate_id_from_filename_and_page(filename, page)
    try:
        response = es.get(index=index_name, id=doc_id)
        return response['_source']
    except Exception as e:
        print(f"获取文档出错: {str(e)}")
        return None


if __name__ == "__main__":
    es = connect_es()
    create_index_if_not_exists(es, "rag")
    # delete_all_documents_by_query(es, "rag")
    # import_document(es, "rag", "test.txt", "1",
    #                 "# 基本概念\n\n\n- LLM ： Large Language Model （大型语言模型）\n- VLM ： Visual-Language Model （视觉语言模型）\n- SFT")
    # import_document(es, "rag", "test.txt", "2",
    #                 "- 输入处理：文本 ->token-> 向量；\n- Tokenization ；\n- Embedding ；\n- 上下文编码；\n- 注意力机制；\n- 前馈网络与层归一化")
    # import_document(es, "rag", "test.txt", "3",
    #                 "# Agent\n\nLLM ：小型语言模型接受输入、思考、输出\n\nAgent ： LLM+ 记忆 + 工具 + 规划")

    # fulltext_results = search_full_text(es, "rag", "content", "大型语言模型")
    # for hit in fulltext_results["hits"]:
    #     print(f"{hit['_source']['filename']} (page: {hit['_source']['page']})")

    doc = get_document_by_filename_and_page(es, "rag", "息壤", "3")
    if doc:
        print(f"Content: {doc['content']}")
    # pprint.pprint(fulltext_results)

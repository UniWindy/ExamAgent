import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import faiss
from docling.backend.docling_parse_v2_backend import DoclingParseV2DocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling_core.transforms.serializer.base import BaseDocSerializer, SerializationResult
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.markdown import MarkdownPictureSerializer
from docling_core.types import DoclingDocument
from docling_core.types.doc import PictureItem
from dotenv import load_dotenv
from langchain_community.docstore import InMemoryDocstore
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from openai import OpenAI
from typing_extensions import override

from es_interface import connect_es, create_index_if_not_exists, import_document
from parsed_reports_merging import PageTextPreparation
from pdf_parsing import PDFParser, JsonReportProcessor
from text_splitter import TextSplitter

load_dotenv(override=True)
_log = logging.getLogger(__name__)
client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4", dashscope_api_key="sk-6928260a04e543779a7e9c6aaab11f5b"
)
index = faiss.IndexFlatL2(len(embeddings.embed_query("hello world")))
vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={}
)


class AnnotationPictureSerializer(MarkdownPictureSerializer):
    @override
    def serialize(
            self,
            *,
            item: PictureItem,
            doc_serializer: BaseDocSerializer,
            doc: DoclingDocument,
            **kwargs: Any,
    ) -> SerializationResult:
        text_parts: list[str] = []
        for annotation in item.annotations:
            # if isinstance(annotation, PictureDescriptionData):
            text_parts.append(f"Picture description: {annotation}")

        text_res = "\n".join(text_parts)
        text_res = doc_serializer.post_process(text=text_res)
        return create_ser_result(text=text_res, span_source=item)


def describe_pictures(data):
    for picture in data["pictures"]:
        base64_image = picture["image"]["uri"]
        completion = client.chat.completions.create(
            model="qwen-vl-plus",
            messages=[{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": base64_image}},
                {"type": "text", "text": "请用几句话描述这张图片，以一句总结开头，然后详细描述图片内容，务必精确和清晰。"},
            ]}]
        )
        describe = completion.choices[0].message.content
        # 去掉多余的换行符和md格式的*号加粗字符
        cleaned_text = re.sub(r'[\n*]', '', describe)
        picture["annotations"].append(cleaned_text)


def main():
    start_time = time.time()
    logging.basicConfig(level=logging.INFO)
    EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
    MAX_TOKENS = 512

    data_folder = Path(__file__).parent / "pdfs"  # 修正路径
    output_dir = Path("scratch")
    output_dir.mkdir(exist_ok=True)  # 确保输出目录存在

    # 获取所有PDF文件
    pdf_files = list(data_folder.glob("*.pdf"))
    
    for pdf_path in pdf_files:
        pdf_name = pdf_path.name
        input_doc_path = data_folder / pdf_name
        _log.info(f"Processing PDF: {pdf_name}")
        
        from_beginning = False
        if (from_beginning):
            # 初始化转换器配置
            pipeline_options = PdfPipelineOptions(
                do_ocr=True,
                ocr_options=RapidOcrOptions(lang=['chinese']),
                generate_picture_images=True,
                images_scale=2,
            )
            # 初始化转换器
            doc_converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_cls=StandardPdfPipeline,
                        pipeline_options=pipeline_options,
                        backend=DoclingParseV2DocumentBackend
                    )
                }
            )
            # 文档转换
            conv_res = doc_converter.convert(input_doc_path)
            doc = conv_res.document

            pdf_parser = PDFParser(
                output_dir="./scratch/01_parsed_reports"
            )

            # 转为dict并做图片理解
            data = conv_res.document.export_to_dict()
            describe_pictures(data)
            doc_filename = conv_res.input.file.stem
            with (output_dir / f"{doc_filename}_raw.json").open("w", encoding="utf-8") as fp:
                json.dump(data, fp, indent=2, ensure_ascii=False)

            # json内容整合
            processor = JsonReportProcessor()
            processed_report = processor.assemble_report(conv_res, data)
            with (output_dir / f"{doc_filename}.json").open("w", encoding="utf-8") as fp:
                json.dump(processed_report, fp, indent=2, ensure_ascii=False)

            # json内容按页合并
            ptp = PageTextPreparation()
            full_report_text = ptp.process_report(processed_report)
            report = {"metainfo": processed_report['metainfo'], "content": full_report_text}
            with (output_dir / f"{doc_filename}_merged.json").open('w', encoding='utf-8') as file:
                json.dump(report, file, indent=2, ensure_ascii=False)

            # 分块
            text_splitter = TextSplitter()
            updated_report = text_splitter._split_report(report)
            with open(output_dir / f"{doc_filename}_chunked.json", 'w', encoding='utf-8') as file:
                json.dump(updated_report, file, indent=2, ensure_ascii=False)

        # 存入向量库
        chunked_file_path = output_dir / f"{pdf_path.stem}_chunked.json"
        if chunked_file_path.exists():
            with open(chunked_file_path, 'r', encoding='utf-8') as file:
                updated_report = json.load(file)
            documents = []
            file_name = updated_report["metainfo"]["sha1_name"]
            for chunk in updated_report["content"]["chunks"]:
                document = Document(page_content=chunk["text"], metadata={"file_name": file_name, "page": chunk["page"]})
                documents.append(document)
                vector_store.add_documents(documents=[document])
            vector_store.save_local("faiss_db")

            # page存入es数据库
            es = connect_es()
            create_index_if_not_exists(es, "rag")
            for page in updated_report["content"]["pages"]:
                import_document(es, "rag", file_name, page["page"], page["text"])
        else:
            _log.warning(f"Chunked file not found: {chunked_file_path}")

    _log.info("All PDF files processed.")


if __name__ == "__main__":
    main()

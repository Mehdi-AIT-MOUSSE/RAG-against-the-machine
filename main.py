





# from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
# from pathlib import Path

# dir = Path('practice_data')
# code_files = list(dir.rglob("*.py"))
# md_files = list(dir.rglob("*.md"))

# try:
#     code_data = [f.read_text() for f in code_files]
#     md_data = [f.read_text() for f in md_files]
# except Exception as err:
#     print(err)
#     exit()

# md_spliter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=50,
#     add_start_index=True
# )

# md_chunks = md_spliter.create_documents(md_data)

# code_spliter = RecursiveCharacterTextSplitter().from_language(
#     language=Language.PYTHON,
#     chunk_size=1000,
#     chunk_overlap=50,
#     add_start_index=True
# )

# code_chunks = code_spliter.create_documents(code_data)

# print("*" * 30)
# print("md Chunks")
# print("*" * 30)

# for i, chunk in enumerate(md_chunks):
#     print("chunk ", i)
#     print(chunk.page_content)
#     print("-"*30)

# print("*" * 30)
# print("Code Chunks")
# print("*" * 30)

# for i, chunk in enumerate(code_chunks):
#     print("chunk ", i)
#     print(chunk.page_content)
#     print("-"*30)


# # print("Code data:")
# # for c in code_data:
# #     print(c)

# # print("-" * 30)
# # print("\nmd data:")
# # for m in md_data:
# #     print(m)

# # data_spliter = RecursiveCharacterTextSplitter(
# #     chunk_size=200,
# #     chunk_overlap=50,
# #     add_start_index=True
# # )

# # # ////////////////////////////////////////////////////////////////////////

# # # Text

# # with open("data.txt") as f:
# #     data = f.read()

# # chunks = data_spliter.create_documents([data])

# # for i, chunk in enumerate(chunks):
# #     print("chunk ", i)
# #     start = chunk.metadata["start_index"] 
# #     end = len(chunk.page_content) + start
# #     print(chunk.page_content == data[start:end])
# #     print("-"*30)


# # # ////////////////////////////////////////////////////////////////////////

# # # Code 

# # with open("code.py") as f:
# #     data = f.read()

# # c = RecursiveCharacterTextSplitter.from_language(
# #     language=Language.PYTHON,
# #     chunk_size=200,
# #     chunk_overlap=50,
# #     add_start_index=True
# # )

# # chunks = c.create_documents([data])



# # for i, chunk in enumerate(chunks):
# #     print("chunk ", i)
# #     start = chunk.metadata["start_index"] 
# #     end = len(chunk.page_content) + start
# #     print(chunk.page_content)
# #     print(start, " => ", end)
# #     print("-"*30 + '\n')




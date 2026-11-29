FROM public.ecr.aws/lambda/python:3.9
RUN pip install onnxruntime pillow numpy requests
COPY lambda_function.py clothing-model.onnx ./
CMD ["lambda_function.lambda_handler"]
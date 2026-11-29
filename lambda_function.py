import numpy as np
import onnxruntime as ort
from PIL import Image
import requests
from io import BytesIO
session =ort.InferenceSession('clothing-model.onnx')
def preprocess_image(image_url):
    response=requests.get(image_url)
    img=Image.open(BytesIO(response.content)).convert('RGB')
    img= img.resize((299,299),Image.BILINEAR)
    x=np.array(img,dtype=np.float32)
    x= x / 127.5
    x= x - 1.0
    X=np.expand_dims(x,axis=0)
    return X
def lambda_handler(event,context):
    url=event['url']
    X=preprocess_image(url)
    input_name=session.get_inputs()[0].name
    output_name=session.get_outputs()[0].name
    preds=session.run([output_name],{input_name:X})[0]
    classes=['dress','hat','longsleeve','outwear','pants','shirt','shoes','shorts','skirt','t-shirt']
    best_class=classes[np.argmax(preds[0])]
    return {'prediction':best_class}
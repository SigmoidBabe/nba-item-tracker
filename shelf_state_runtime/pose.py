"""TensorRT execution and GPU letterboxing for Ultralytics YOLO pose engines."""
import numpy as np
import cupy as cp
import tensorrt as trt

_RESIZE = cp.RawKernel(r'''
extern "C" __global__ void letterbox(const unsigned char* src, float* dst,
 int h, int w, int oh, int ow, int nh, int nw, int top, int left) {
 int i = blockDim.x * blockIdx.x + threadIdx.x;
 if (i >= oh * ow * 3) return;
 int c = i / (oh * ow), y = (i / ow) % oh, x = i % ow;
 float value = 114.f;
 if (x >= left && x < left + nw && y >= top && y < top + nh) {
   float fx = ((x - left + .5f) * w / nw) - .5f;
   float fy = ((y - top + .5f) * h / nh) - .5f;
   fx = fmaxf(0.f, fminf(fx, w - 1.f)); fy = fmaxf(0.f, fminf(fy, h - 1.f));
   int x0 = (int)fx, y0 = (int)fy, x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
   float dx = fx - x0, dy = fy - y0; int b = 2 - c;
   value = (1-dy)*((1-dx)*src[(y0*w+x0)*3+b]+dx*src[(y0*w+x1)*3+b])
         + dy*((1-dx)*src[(y1*w+x0)*3+b]+dx*src[(y1*w+x1)*3+b]);
 }
 dst[i] = value / 255.f;
}''', 'letterbox')


# Candidates are sorted by descending score before this kernel. Greedy NMS is
# sequential by definition: a candidate is suppressed only by a kept box.
_NMS = cp.RawKernel(r'''
extern "C" __global__ void greedy_nms(const float* boxes, unsigned char* keep,
                                       int count, float threshold) {
    if (blockIdx.x || threadIdx.x) return;
    for (int i = 0; i < count; ++i) {
        const float* a = boxes + 4 * i;
        float area_a = fmaxf(a[2] - a[0], 0.f) * fmaxf(a[3] - a[1], 0.f);
        bool suppressed = false;
        for (int j = 0; j < i; ++j) {
            if (!keep[j]) continue;
            const float* b = boxes + 4 * j;
            float iw = fmaxf(fminf(a[2], b[2]) - fmaxf(a[0], b[0]), 0.f);
            float ih = fmaxf(fminf(a[3], b[3]) - fmaxf(a[1], b[1]), 0.f);
            float inter = iw * ih;
            float area_b = fmaxf(b[2] - b[0], 0.f) * fmaxf(b[3] - b[1], 0.f);
            if (inter / fmaxf(area_a + area_b - inter, 1e-9f) > threshold) {
                suppressed = true;
                break;
            }
        }
        keep[i] = !suppressed;
    }
}''', 'greedy_nms')


class PoseEngine:
    def __init__(self, path, size, confidence, iou, device_id, batch_size=8):
        self.device = cp.cuda.Device(device_id)
        self.device.use()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise ValueError('Could not deserialize TensorRT engine')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise ValueError('Could not create TensorRT execution context')
        self.inputs = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                       if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
        self.outputs = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                        if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise ValueError('Expected one input and one raw YOLO pose output tensor')
        shape = tuple(self.engine.get_tensor_shape(self.inputs[0]))
        if len(shape) != 4:
            raise ValueError('Expected NCHW input')
        self.height, self.width = size
        target = (batch_size, 3, self.height, self.width)
        self.batch_size = batch_size
        if any(a != -1 and a != b for a, b in zip(shape, target)):
            raise ValueError(f'Engine input shape {shape} does not match {target}')
        if not self.context.set_input_shape(self.inputs[0], target):
            raise ValueError(f'Engine does not accept input shape {target}')
        self.confidence, self.iou = confidence, iou

    def infer(self, image):
        return self.infer_batch([image])[0]

    def infer_batch(self, images):
        if not images or len(images) > self.batch_size:
            raise ValueError('Batch must contain between 1 and batch_size images')
        self.device.use()
        inp = cp.zeros((self.batch_size, 3, self.height, self.width), dtype=cp.float32)
        transforms = []
        inputs = []
        for index, image in enumerate(images):
            image = cp.ascontiguousarray(cp.asarray(image))
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != cp.uint8:
                raise ValueError('Frame image must be BGR uint8 HWC')
            inputs.append(image)
            h, w = image.shape[:2]
            scale = min(self.width / w, self.height / h)
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            left, top = (self.width - nw) // 2, (self.height - nh) // 2
            n = 3 * self.height * self.width
            _RESIZE(((n + 255) // 256,), (256,), (image, inp[index], h, w, self.height, self.width, nh, nw, top, left))
            transforms.append((h, w, nh, nw, top, left))
        dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.inputs[0])))
        if dtype != np.float32:
            inp = inp.astype(dtype)
        shape = tuple(self.context.get_tensor_shape(self.outputs[0]))
        if any(d < 0 for d in shape):
            raise ValueError(f'Unresolved output shape: {shape}')
        out = cp.empty(shape, dtype=trt.nptype(self.engine.get_tensor_dtype(self.outputs[0])))
        self.context.set_tensor_address(self.inputs[0], inp.data.ptr)
        self.context.set_tensor_address(self.outputs[0], out.data.ptr)
        stream = cp.cuda.get_current_stream()
        if not self.context.execute_async_v3(stream.ptr):
            raise RuntimeError('TensorRT execution failed')
        if len(out.shape) != 3 or out.shape[0] != self.batch_size:
            raise ValueError(f'Expected batched raw YOLO pose output, got {out.shape}')
        return [self._decode(out[i], *transform) for i, transform in enumerate(transforms)]

    def _decode(self, pred, h, w, nh, nw, top, left):
        if pred.ndim != 2:
            raise ValueError(f'Expected raw YOLO pose output, got {pred.shape}')
        if pred.shape[0] == 56:
            pred = pred.T
        if pred.shape[1] != 56:
            raise ValueError(f'Expected 56 channels (one class, 17 keypoints), got {pred.shape}')
        # Decode and sort on the GPU; normalize to float32 for the NMS kernel.
        pred = pred[pred[:, 4] >= self.confidence].astype(cp.float32, copy=False)
        if not pred.shape[0]:
            return [], []
        pred = pred[cp.argsort(-pred[:, 4])]
        xywh = pred[:, :4]
        boxes = cp.ascontiguousarray(cp.column_stack((
            xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2)))
        keep = cp.empty(pred.shape[0], dtype=cp.uint8)
        _NMS((1,), (1,), (boxes, keep, np.int32(pred.shape[0]), np.float32(self.iou)))
        selected = keep.astype(cp.bool_)
        boxes = boxes[selected]
        keypoints = pred[selected, 5:].reshape(-1, 17, 3)
        boxes[:, [0, 2]] = cp.clip((boxes[:, [0, 2]] - left) / (nw / w), 0, w)
        boxes[:, [1, 3]] = cp.clip((boxes[:, [1, 3]] - top) / (nh / h), 0, h)
        keypoints[:, :, 0] = (keypoints[:, :, 0] - left) / (nw / w)
        keypoints[:, :, 1] = (keypoints[:, :, 1] - top) / (nh / h)
        # Only the final selected detections cross back to the CPU.
        return cp.asnumpy(boxes).tolist(), cp.asnumpy(keypoints).tolist()

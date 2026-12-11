from typing import List, Tuple

from libc.stdint cimport int32_t
from libcpp.string cimport string
from libcpp.utility cimport pair
from libcpp.vector cimport vector

import numpy
cimport numpy

from deepshogi.config import MODEL_OUTPUT_PACK_SIZE, MODEL_OUTPUT_SIZE
from deepshogi.validation import validate_device_ids, validate_inference_sizes
from pyx.inference cimport InferenceModel, InferenceProcessor
from pyx.move cimport Move


cdef class NativeInferenceModel:
    cdef InferenceModel *model

    @staticmethod
    def get_available_gpus() -> List[int]:
        '''Return the IDs of available GPUs.
        Returns:
            list[int]: Available GPU IDs.
        '''
        return InferenceModel.getAvailableGPUs()

    def __cinit__(self, model: str, gpu: int, fp16: bool, deterministic: bool) -> None:
        '''Creates a model object.
        Args:
            model (str): Path to the model file
            gpu (int): ID of the GPU to use
            fp16 (bool): True to compute with FP16
            deterministic (bool): True to make computation results reproducible
        '''
        self.model = new InferenceModel(model.encode('utf-8'), gpu, fp16, deterministic)

    def __dealloc__(self) -> None:
        del self.model

    def forward(self, inputs: numpy.ndarray, masks: numpy.ndarray) -> numpy.ndarray:
        '''Runs inference.
        Args:
            inputs (numpy.ndarray): Input data
            masks (numpy.ndarray): Output data mask
        Returns:
            numpy.ndarray: Output data
        '''
        cdef numpy.ndarray[numpy.float32_t, ndim=2, mode="c"] outputs = numpy.zeros(
            (inputs.shape[0], MODEL_OUTPUT_SIZE), dtype=numpy.float32)

        cdef int32_t size = <int32_t>inputs.shape[0]
        cdef int32_t* in_data = <int32_t*> inputs.data
        cdef int32_t* mask_data = <int32_t*> masks.data
        cdef float* out_data = <float*> outputs.data

        self.model.forward(in_data, mask_data, out_data, size)

        return outputs


cdef class NativeInferenceProcessor:
    cdef InferenceProcessor* processor

    def __cinit__(
        self, model: str,
        gpus: List[int],
        fp16: bool,
        deterministic: bool,
        batch_size: int,
        threads_per_gpu: int,
        cache_size: int,
    ) -> None:
        '''Create the native inference processor.
        Args:
            model (str): Model file path.
            gpus (list[int]): Device IDs to use (CPU: -1).
            fp16 (bool): True to use half precision.
            deterministic (bool): True for reproducible results.
            batch_size (int): Inference batch size.
            threads_per_gpu (int): Inference threads per device.
            cache_size (int): Inference cache capacity.
        '''
        # Validate configuration and integer ranges before C++ conversion or thread creation.
        validate_inference_sizes(len(gpus), batch_size, threads_per_gpu)
        validate_device_ids(gpus, InferenceModel.getAvailableGPUs())

        cdef vector[int32_t] gpu_vector
        for gpu in gpus:
            gpu_vector.push_back(gpu)

        # Convert Python arguments to C++ types, then release the GIL to load the processor.
        cdef string model_path = model.encode('utf-8')
        cdef bint use_fp16 = fp16
        cdef bint use_deterministic = deterministic
        cdef int32_t batch_size_int = batch_size
        cdef int32_t threads_per_gpu_int = threads_per_gpu
        cdef int32_t cache_size_int = cache_size
        with nogil:
            self.processor = new InferenceProcessor(
                model_path, gpu_vector, use_fp16, use_deterministic,
                batch_size_int, threads_per_gpu_int, cache_size_int)

    def __dealloc__(self) -> None:
        '''Destroy the processor and wait for its workers to finish.'''
        # Allow other Python threads to run while waiting for the inference workers to finish.
        with nogil:
            del self.processor

    def predict(
        self, board: NativeBoard, # type: ignore
    ) -> Tuple[float, float, List[Tuple[int, float]]]:
        '''Runs inference on the given board.
        Args:
            board (NativeBoard): Board object
        Returns:
            Tuple[float, float, List[Tuple[int, float]]]:
                Evaluation value from Black's perspective, predicted moves remaining until the
                game ends, and a list of move codes with their predicted probabilities
        '''
        cdef float value = 0.0
        cdef float remaining_turns = 0.0
        cdef vector[pair[Move, float]] policies

        # Get the evaluation value, the predicted moves remaining until the game ends,
        # and the predicted probability of each legal move
        value = self.processor.predict(board.board, &remaining_turns, &policies)

        return value, remaining_turns, [
            (policies[i].first.getValue(), policies[i].second) for i in range(policies.size())]

    def execute(self, inputs: numpy.ndarray) -> numpy.ndarray:
        '''Runs inference.
        Args:
            inputs (numpy.ndarray): Input data
        Returns:
            numpy.ndarray: Output data
        '''
        cdef numpy.ndarray[numpy.float32_t, ndim=2, mode="c"] outputs = numpy.empty(
            (inputs.shape[0], MODEL_OUTPUT_SIZE), dtype=numpy.float32)
        cdef numpy.ndarray[numpy.int32_t, ndim=2, mode="c"] masks = numpy.full(
            (inputs.shape[0], MODEL_OUTPUT_PACK_SIZE), -1, dtype=numpy.int32)
        cdef int32_t size = <int32_t>inputs.shape[0]
        cdef int32_t* in_data = <int32_t*> inputs.data
        cdef int32_t* mask_data = <int32_t*> masks.data
        cdef float* out_data = <float*> outputs.data

        self.processor.execute(in_data, mask_data, out_data, size)

        return outputs

    def get_batch_fill_rate(self) -> float:
        '''Get the ratio of inference requests included in the batch.
        Returns:
            float: Ratio of inference requests included in the batch
        '''
        return self.processor.getBatchFillRate()

    def get_cache_hit_rate(self) -> float:
        '''Get the cache hit rate of inference.
        Returns:
            float: Cache hit rate of inference
        '''
        return self.processor.getCacheHitRate()

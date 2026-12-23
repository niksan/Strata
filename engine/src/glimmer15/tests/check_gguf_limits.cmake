# Test the real CLI without a GPU or weights. A supported combination must
# reach model loading. Rejected combinations must fail before that point.
set(ENV{CUDA_VISIBLE_DEVICES} "")
set(ENV{GLIMMER_CHUNK} 1024)
set(ENV{GLIMMER_KV} int8)
set(missing "${CMAKE_CURRENT_BINARY_DIR}/missing-test-model")
function(probe capacity expected)
  execute_process(COMMAND "${runner}" "${missing}" --serve-stdio --capacity "${capacity}"
                  --gguf "${missing}/target.gguf" ${ARGN}
                  RESULT_VARIABLE status ERROR_VARIABLE message TIMEOUT 10)
  string(FIND "${message}" "${expected}" pos)
  if(status EQUAL 0 OR pos EQUAL -1)
    message(FATAL_ERROR "Unexpected result for ${capacity} ${ARGN}: ${status} ${message}")
  endif()
endfunction()
set(draft --draft-gguf "${missing}/draft.gguf")
foreach(capacity 524288 524289 1048576)
  probe(${capacity} "cannot open ${missing}/target.gguf" ${draft} --kv-type int8)
endforeach()
probe(1048577 "capacity must be in [32,1048576]" ${draft})
probe(1048576 "above 262144")
foreach(option "--gpus;2" "--no-draft" "--kv-type;q4" "--vram-budget;24G")
  probe(1048576 "above 262144" ${draft} ${option})
endforeach()

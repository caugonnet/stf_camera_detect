set(CPM_DOWNLOAD_VERSION 0.40.2)
set(CPM_DOWNLOAD_LOCATION "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")

if(NOT EXISTS "${CPM_DOWNLOAD_LOCATION}")
  message(STATUS "Downloading CPM.cmake ${CPM_DOWNLOAD_VERSION}")
  file(
    DOWNLOAD
    "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
    "${CPM_DOWNLOAD_LOCATION}"
    STATUS cpm_download_status
    TLS_VERIFY ON
  )
  list(GET cpm_download_status 0 cpm_download_status_code)
  list(GET cpm_download_status 1 cpm_download_status_message)
  if(NOT cpm_download_status_code EQUAL 0)
    message(FATAL_ERROR "Failed to download CPM.cmake: ${cpm_download_status_message}")
  endif()
endif()

include("${CPM_DOWNLOAD_LOCATION}")

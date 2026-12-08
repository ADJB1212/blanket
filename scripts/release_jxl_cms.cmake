function(use_native_cms_objects)
  # llvm-objcopy renames symbols in native objects.
  target_compile_options(jxl_cms PRIVATE -fno-lto)
  target_compile_options(lcms2 PRIVATE -fno-lto)
endfunction()

cmake_language(DEFER CALL use_native_cms_objects)

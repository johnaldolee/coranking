function build_mex(with_gpu)
%BUILD_MEX Compile the MEX files used by rnx_monte_carlo (Matlab or Octave).
%   BUILD_MEX compiles mex/partition_mex.cpp and mex/overlap_mex.cpp.
%   BUILD_MEX(true) also compiles gpu/rnx_overlap_gpu_mex.cpp; the GPU
%   library (gpu/librnx_metal.dylib or gpu/librnx_cuda.so) must be built
%   first, see gpu/README.md.

    if nargin < 1, with_gpu = false; end
    root = fileparts(fileparts(mfilename('fullpath')));
    is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
    old = pwd; cleanup = onCleanup(@() cd(old));

    cd(fullfile(root, 'mex'));
    for f = {'partition_mex.cpp', 'overlap_mex.cpp'}
        fprintf('Compiling %s\n', f{1});
        if is_octave
            mkoctfile('--mex', '-O2', f{1});
        else
            % LINKEXPORTCPP='' : needed with recent Xcode linkers (our MEX use the C API)
            mex('-O', f{1}, 'LINKEXPORTCPP=');
        end
    end

    if with_gpu
        cd(fullfile(root, 'gpu'));
        if ismac, lib = 'rnx_metal'; rpath = '@loader_path'; else, lib = 'rnx_cuda'; rpath = '$ORIGIN'; end
        fprintf('Compiling rnx_overlap_gpu_mex.cpp against lib%s\n', lib);
        if is_octave
            mkoctfile('--mex', 'rnx_overlap_gpu_mex.cpp', '-L.', ['-l' lib], ['-Wl,-rpath,' rpath]);
        else
            mex('rnx_overlap_gpu_mex.cpp', '-L.', ['-l' lib], 'LINKEXPORTCPP=', ...
                ['LDFLAGS=$LDFLAGS -Wl,-rpath,' rpath]);
        end
    end
    fprintf('Done.\n');
end

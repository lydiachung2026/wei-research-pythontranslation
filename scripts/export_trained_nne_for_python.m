% Export MATLAB trained_nne.mat into a Python-readable JSON skeleton
% Run this in MATLAB R2024b from the folder containing trained_nne.mat:
%   export_trained_nne_for_python

load('trained_nne.mat', 'nne');
S = struct();

S.name = cellstr(nne.name);
S.reg_lamda = nne.reg_lamda;

% Convert tables to structs/arrays, adjust if table variable names differ
S.dim = struct();
S.dim.p = table2array(nne.dim('p',:));
S.dim.a = table2array(nne.dim('a',:));
S.dim.c = table2array(nne.dim('c',:));
S.dim.n = table2array(nne.dim('n',:));
if any(strcmp(nne.dim.Properties.RowNames, 'J'))
    S.dim.J = table2array(nne.dim('J',:));
end

S.stat = struct();
try
    rn = nne.stat.Properties.RowNames;
    for i = 1:numel(rn)
        S.stat.(rn{i}) = table2array(nne.stat(rn{i},:));
    end
catch ME
    warning('Could not export nne.stat table automatically: %s', ME.message);
end

S.diff = struct();
try
    S.diff.q1 = nne.diff.q1; S.diff.q2 = nne.diff.q2; S.diff.w = nne.diff.w;
catch
    S.diff.q1 = inf; S.diff.q2 = inf; S.diff.w = [];
end

S.net = struct();
S.net.layers = {};
try
    L = nne.net.Layers;
    learn = nne.net.Learnables;
    for i = 1:numel(L)
        layer = L(i);
        T = struct();
        T.name = layer.Name;
        T.class = class(layer);
        if contains(lower(class(layer)), 'fullyconnected')
            T.type = 'fullyConnected';
            rows = strcmp(learn.Layer, layer.Name);
            params = learn(rows,:);
            for r = 1:height(params)
                pname = char(params.Parameter(r));
                val = extractdata(params.Value{r});
                if strcmpi(pname, 'Weights')
                    T.weights = val;
                elseif strcmpi(pname, 'Bias')
                    T.bias = val(:)';
                end
            end
        elseif contains(lower(class(layer)), 'relu')
            T.type = 'relu';
        elseif contains(lower(class(layer)), 'tanh')
            T.type = 'tanh';
        elseif contains(lower(class(layer)), 'sigmoid')
            T.type = 'sigmoid';
        elseif contains(lower(class(layer)), 'featureinput') || contains(lower(class(layer)), 'input')
            T.type = 'input';
        else
            T.type = class(layer);
            warning('Unsupported layer exported as metadata only: %s (%s)', layer.Name, class(layer));
        end
        S.net.layers{end+1} = T;
    end
catch ME
    error('Could not export nne.net. Inspect dlnetwork manually. Original error: %s', ME.message);
end

json = jsonencode(S);
fid = fopen('trained_nne_exported.json', 'w');
fwrite(fid, json, 'char');
fclose(fid);
fprintf('Wrote trained_nne_exported.json\n');

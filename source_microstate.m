%% microstate clustering

Path = 'E:\EEG-pain-datasets\eyes-closed\results\source_all\';
% Initialize an empty microstate cohort object
coh = microstate.cohort ; 

% Loop over scans
% for iSubject = 1:88
% for iSubject = 89:106
% for iSubject = 107:162
% for iSubject = 163:188
for iSubject = 1:188
    DataFile = fullfile(Path, sprintf('rawdata%03d.mat', iSubject));
    ResultsFile = fullfile(Path, sprintf('downsource%03d.mat', iSubject));
    % Load the data files
    bst_data = load(DataFile);
    bst_source = load(ResultsFile);
    
    % Make an empty microstate individual
    ms = microstate.individual; 
    modality = 'source' ; % could be 'eeg' or 'meg' instead
    ms = ms.import_brainstorm(bst_data,bst_source);
    
    % Add the individual to the cohort
    coh = coh.add_individuals(ms,'cond',5000); 
end

coh = coh.cluster_global(5) ;
 
savePath = 'E:\EEG-pain-datasets\eyes-closed\results\cohresults_scheafer';
coh_filename = fullfile(savePath, 'coh_all.mat');
save(coh_filename, 'coh', '-v7.3');

% [coh,optimum_k,k_values,maps_all_k,gev_all_k] = coh.cluster_globalkoptimum('kmin',2,'kmax',7); 
% 
% savePath = 'E:\EEG-pain-datasets\eyes-closed\results\cohresults_scheafer';
% results_filename = fullfile(savePath, 'clustering_hc1.mat');
% save(results_filename, 'optimum_k', 'k_values', 'maps_all_k', 'gev_all_k');

template = load('atlas\Scheafer.mat');
layout = struct ; 
layout.tissue = {template.Scouts.Label}'; 
layout.Vertices = {template.Scouts.Vertices}'; 
for i = 1:100
    layout.Vertices{i} = layout.Vertices{i}'; 
end

coh.plot('globalmaps',layout,'cscale',[0.2,1]); 

%% backfitting

% % Back-fit to the data and calculate GEV
coh1 = load('E:\EEG-pain-datasets\eyes-closed\results\cohresults_scheafer\coh_hc.mat').coh;
globalmaps1 = coh1.globalmaps; clear coh1
coh2 = load('E:\EEG-pain-datasets\eyes-closed\results\cohresults_scheafer\coh_p1.mat').coh;
globalmaps2 = coh2.globalmaps; clear coh2
coh3 = load('E:\EEG-pain-datasets\eyes-closed\results\cohresults_scheafer\coh_p2.mat').coh;
globalmaps3 = coh3.globalmaps; clear coh3
coh4 = load('E:\EEG-pain-datasets\eyes-closed\results\cohresults_scheafer\coh_p3.mat').coh;
globalmaps4 = coh4.globalmaps; clear coh4
Path1 = 'E:\EEG-pain-datasets\eyes-closed\results\source_all\';

order_HC      = ['A','B','D','E','C'];
order_mild    = ['D','E','C','B','A'];
order_mod     = ['B','A','D','C','E'];
order_severe  = ['D','B','A','E','C'];

% 四组 maps：
maps_HC      = globalmaps1;   % size = nChan × 5
maps_mild    = globalmaps2;
maps_mod     = globalmaps3;
maps_severe  = globalmaps4;

target = ['A','B','C','D','E'];

reorder_maps = @(maps,order) maps(:, arrayfun(@(x) find(order==x), target));

globalmaps11     = reorder_maps(maps_HC,     order_HC);
globalmaps22   = reorder_maps(maps_mild,   order_mild);
globalmaps33    = reorder_maps(maps_mod,    order_mod);
globalmaps44 = reorder_maps(maps_severe, order_severe);

all_groups = cat(3, globalmaps11, globalmaps22, globalmaps33, globalmaps44);  

[nChan, nMS, nGroups] = size(all_groups);

big_maps = zeros(nChan, nMS * nGroups);

% 依次放入 big_maps：A1 A2 A3 A4 | B1 B2 B3 B4 | ...
col = 1;
for ms = 1:nMS          % MSA→MSB→MSC→MSD→MSE
    for g = 1:nGroups   
        big_maps(:, col) = all_groups(:, ms, g);
        col = col + 1;
    end
end


% Initialize an empty microstate cohort object
coh = microstate.cohort ; 
all_durations = [];
% Loop over scans
rng('default') % for reproducibility
for iSubject = 1:88
% for iSubject = 89:106
% for iSubject = 107:162
% for iSubject = 163:188
    % Make an empty microstate individual
    ms = microstate.individual; 
    DataFile = fullfile(Path1, sprintf('rawdata%03d.mat', iSubject));
    ResultsFile = fullfile(Path1, sprintf('downsource%03d.mat', iSubject));
    % Load the data files
    bst_data = load(DataFile);
    bst_source = load(ResultsFile);
    modality = 'source' ; % could be 'eeg' or 'meg' instead
    ms = ms.import_brainstorm(bst_data,bst_source);
    % Add the global maps to the microstate individual
    ms.maps = big_maps; 
    % Backfit the globalmaps to the data
    ms = ms.cluster_alignmaps ; 

    lbl = ms.label;                  

    % 每个家族对应的 map 索引
    family_sets = {
        1:4      % family 1 = A (A1~A4)
        5:8      % family 2 = B
        9:12     % family 3 = C
        13:16    % family 4 = D
        17:20    % family 5 = E
    };

    new_lbl = nan(size(lbl));
    for f = 1:numel(family_sets)
        new_lbl(ismember(lbl, family_sets{f})) = f;  
    end

    ms.label = new_lbl;               
    % =========================================

    % Calculate
    % ms = ms.stats_syntax;  
    % individual_duration = ms.stats.syntax; % 每个duration为1x4
    ms = ms.stats_duration;
    individual_duration = ms.stats.duration;
    % ms = ms.stats_coverage;
    % individual_duration = ms.stats.coverage;
    % ms = ms.stats_occurrence;
    % individual_duration = ms.stats.occurrence;
    
    % 将当前个体的duration数据添加到存储结构中
    all_durations = [all_durations; individual_duration];

    % Add the individual to the cohort but don't save the data
    scanNum = 1; % 1 if first scan, 2 if 2nd scan
    condition = ['scan' scanNum] ; % scan1 if first scan, scan2 if 2nd
    coh = coh.add_individuals(ms,condition,0) ; 
end



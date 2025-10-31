% generate_testing7.m — Based on generate_testing5.m, plus all 2020 dates for the same states
close all;

start_t = datetime('02/29/0020','Format','MM/dd/uuuu');
end_t = datetime('01/11/0023','Format','MM/dd/uuuu');
start_t_corrected = datetime(year(start_t) + 2000, month(start_t), day(start_t));
end_t_corrected = datetime(year(end_t) + 2000, month(end_t), day(end_t));

test_volume = readmatrix('testing_volume.txt');
test_vol_dates = datetime('01/01/0020', 'Format','MM/dd/uuuu') : datetime('07/16/0022','Format','MM/dd/uuuu');
test_vol_dates_corrected = test_vol_dates + calyears(2000); % 0020 → 2020

true_cases = readtable('recovered_true_case_fit.csv');
true_cases.date = datetime(true_cases.Date, 'Format', 'MM/dd/uuuu') + calyears(2000);

confirmed_case = readtable('cases_refined_fit.csv'); % it should be cases_refined fit
confirmed_case.date = datetime(confirmed_case.date, 'Format', 'MM/dd/uuuu') + calyears(2000); % 0020 → 2020

%RNA mobility omitted

RNA_data = readtable('training_set_new.csv');
RNA_data.Date = datetime(RNA_data.Date, 'InputFormat', 'dd-MMM-yy', 'Locale', 'en_US');
% Fix year if needed (e.g., 0020 → 2020)
if year(RNA_data.Date(1)) < 2000
    RNA_data.Date = RNA_data.Date + calyears(2000);
end

st_info = readtable('state_info.csv');
st_info.State = strrep(st_info.State, ' ', '');

% =============================================================================
% Pre-load weather data from temperature and precipitation folder
% =============================================================================
fprintf('Pre-loading weather data for performance optimization...\n');
weather_data_cache = containers.Map();

for i = 1:height(st_info)
    state_code = st_info.Code{i};
    weather_file = sprintf("temperature and precipitation/('%s US',).csv", state_code);
    
    if isfile(weather_file)
        try
            temp_data = readtable(weather_file);
            temp_data.Date = datetime(temp_data.Date, 'InputFormat', 'yyyy-MM-dd');
            weather_data_cache(state_code) = temp_data;
            
            if i == 1
                fprintf('Debug: Column names in weather file: %s\n', strjoin(temp_data.Properties.VariableNames, ', '));
            end
            
            if mod(i, 10) == 0
                fprintf('Loaded weather data for %d/%d states\n', i, height(st_info));
            end
        catch ME
            fprintf('Warning: Failed to load weather data for %s: %s\n', state_code, ME.message);
        end
    else
        fprintf('Warning: Weather file not found for %s\n', state_code);
    end
end

fprintf('Weather data pre-loading completed!\n');

% MODIFIED: Use date-state combinations from training_set_new.csv,
%           PLUS all dates in 2020 for the same states (22 states)
fprintf('=== Using training_set_new combinations + all 2020 dates for those states ===\n');

% Base combinations from training_set_new
unique_combinations = unique(RNA_data(:, {'Date', 'State'}));

% Identify the states that appear in training_set_new (expected 22)
states_22 = unique(unique_combinations.State);

% Build all dates in 2020
all_dates_2020 = (datetime(2020,1,1):datetime(2020,12,31))';

% Construct the (Date, State) cartesian set for 2020 and these states
states_tile = repmat(states_22, length(all_dates_2020), 1); % cell matrix
state_col = reshape(states_tile, [], 1);                    % cell column

date_col = repelem(all_dates_2020, numel(states_22));       % datetime column

add_combinations_2020 = table(date_col, state_col, 'VariableNames', {'Date','State'});

% Union with the base combinations and re-unique
unique_combinations = unique([unique_combinations; add_combinations_2020]);

num_combinations = height(unique_combinations);
fprintf('Total date-state combinations after 2020 expansion: %d\n', num_combinations);
fprintf('Date range: %s to %s\n', datestr(min(unique_combinations.Date)), datestr(max(unique_combinations.Date)));

% Get unique states and dates for summary
unique_states = unique(unique_combinations.State);
unique_dates = unique(unique_combinations.Date);
fprintf('Unique states: %d\n', length(unique_states));
fprintf('Unique dates: %d\n', length(unique_dates));
fprintf('States: %s\n', strjoin(unique_states, ', '));

% Initialize the dataframe
new_dataset = table();
row_idx = 1;
skipped_rows = 0;

% Process each date-state combination
for combo_idx = 1:num_combinations
    date = unique_combinations.Date(combo_idx);
    state_code = unique_combinations.State{combo_idx};
    
    % Find state info
    state_row = strcmp(st_info.Code, state_code);
    if ~any(state_row)
        fprintf('Warning: State %s not found in state_info, skipping\n', state_code);
        continue;
    end

    state_name = st_info.State{state_row};
    population = st_info.Population(state_row);
    density = st_info.Density(state_row);

    conf_col = find(strcmp(confirmed_case.Properties.VariableNames, state_name));
    if isempty(conf_col) || conf_col > width(confirmed_case)
        warning('Missing confirmed_case column for state: %s', state_name);
        continue;
    end

    % Get RNA and weather data for this specific date-state combination
    rna_idx = strcmp(RNA_data.State, state_code) & (RNA_data.Date == date);
    if any(rna_idx)
        % Option 1: Get from training_set_new.csv
        rna_row = RNA_data(rna_idx, :);
        rna = mean(rna_row.RNA);
        precip = mean(rna_row.precipitation);
        temp = mean(rna_row.temperature);
    else
        % Option 2: No RNA data available - mark as NaN for later filling
        rna = NaN;
        
        if weather_data_cache.isKey(state_code)
            state_weather = weather_data_cache(state_code);
            format_date = datetime(date,'Format','yyyy-MM-dd');
            
            % Find matching dates
            matching_dates = state_weather(state_weather.Date == format_date, :);
            
            if isempty(matching_dates)
                precip = 0;
                temp = 0;
            else
                precip = mean(matching_dates{:, "DailyAveragePrecipitation"});
                
                % Try different possible temperature column names
                temp_col_names = {"DailyAverageTemperatureCalculated_F_", ...
                                  "DailyAverageTemperatureCalculatedF", ...
                                  "DailyAverageTemperatureCalculated", ...
                                  "DailyAverageTemperatureCalculated__F_"};
                
                temp = 0; % Default value
                for col_idx = 1:length(temp_col_names)
                    try
                        temp = mean(matching_dates{:, temp_col_names{col_idx}});
                        break; % Found the column, stop trying
                    catch
                        continue; % Try next column name
                    end
                end
            end
        else
            fprintf('Warning: %s %s: No weather data available\n', state_code, datestr(date));
            precip = 0;
            temp = 0;
        end
    end

    % Extract from confirmed case
    conf_row = find(confirmed_case.date == date);
    if ~isempty(conf_row)
        confirmed_val = confirmed_case{conf_row, conf_col};
        confirmed_rate = confirmed_val / population * 1e6;
    else
        confirmed_rate = 0;
    end

    % Extract from testing volume
    test_date_idx = find(test_vol_dates_corrected == date);
    state_idx_51 = find(strcmp(st_info.Code, state_code));
    if ~isempty(test_date_idx) && ~isempty(state_idx_51)
        test_vol = test_volume(state_idx_51, test_date_idx);
        test_rate = test_vol / population * 1e6;
    else
        test_vol = 0;
        test_rate = 0;
    end

    % Check if all key features are zero (skip completely empty rows)
    key_features = [rna, precip, temp, confirmed_rate, test_vol, test_rate];
    if all(key_features == 0)
        skipped_rows = skipped_rows + 1;
        if mod(skipped_rows, 100) == 0
            fprintf('Skipped %d rows with all-zero features so far...\n', skipped_rows);
        end
        continue;  % Skip this row entirely
    end
    
    % Add rows to the table
    new_dataset(row_idx, :) = table(date, {state_code}, rna, ...
        precip, temp, density, confirmed_rate, test_vol, test_rate, ...
        'VariableNames', {'Date', 'State', 'RNA', ...
        'Precipitation', 'Temperature', 'Density', 'ConfirmedRate', ...
        'TestingVolume', 'TestingRate'});

    row_idx = row_idx + 1;
end

%% Construct and scale the ground truth form
fprintf('=== Generating groundtruth for selected date-state combinations ===\n');

groundtruth_rates = table();
groundtruth_rates.Date = unique_combinations.Date;
groundtruth_rates.State = unique_combinations.State;

groundtruth_rates.GroundTruth1 = NaN(height(groundtruth_rates),1);
groundtruth_rates.GroundTruth2 = NaN(height(groundtruth_rates),1);

fprintf('Groundtruth table initialized with %d date-state combinations\n', height(groundtruth_rates));

% GroundTruth1 — only where RNA_data provides rows (unchanged behavior)
for i = 1:height(RNA_data)
    idx = find(groundtruth_rates.Date == RNA_data.Date(i) & ...
               strcmp(groundtruth_rates.State, RNA_data.State{i}));
    if isempty(idx), continue; end
    
    code = RNA_data.State{i};
    pop = st_info.Population(strcmp(st_info.Code, code));
    
    cases = max(RNA_data.true_cases(i), 0);
    scaled_rate = 25 * sqrt(cases / pop); 
    groundtruth_rates.GroundTruth1(idx) = scaled_rate;
end

% GroundTruth2 — only for combinations that exist in unique_combinations
state_columns = true_cases.Properties.VariableNames(...
    ~strcmp(true_cases.Properties.VariableNames, 'date'));

for j = 1:height(true_cases)
    current_date = true_cases.date(j);

    for k = 1:length(state_columns)
        raw_state_name = state_columns{k};
        standardized_name = lower(strrep(raw_state_name, ' ', ''));
    
        state_match = find(strcmpi(...
            strrep(st_info.State, ' ', ''), ...
            standardized_name));
        
        if isempty(state_match), continue; end
        state_code = st_info.Code{state_match};
       
        combination_exists = any(unique_combinations.Date == current_date & ...
                               strcmp(unique_combinations.State, state_code));
        if ~combination_exists, continue; end
        
        idx = find(groundtruth_rates.Date == current_date & ...
                 strcmp(groundtruth_rates.State, state_code));
        if isempty(idx), continue; end

        pop = st_info.Population(state_match);
        cases_val = max(true_cases{j, raw_state_name}, 0);
        if pop > 0
            groundtruth_rates.GroundTruth2(idx) = 25 * sqrt(cases_val / pop);
        end
    end
end

%% RNA Filling using Ground Truth
fprintf('=== Starting RNA filling process ===\n');

% First, we need to process Ground Truth to get y values for RNA filling
fprintf('Processing Ground Truth data...\n');

% Calculate y from groundtruth (merge GroundTruth1 and GroundTruth2)
y_values = zeros(height(groundtruth_rates), 1);
for i = 1:height(groundtruth_rates)
    gt1 = groundtruth_rates.GroundTruth1(i);
    gt2 = groundtruth_rates.GroundTruth2(i);
    
    if ~isnan(gt1) && ~isnan(gt2)
        y_values(i) = (gt1 + gt2) / 2;
    elseif ~isnan(gt1)
        y_values(i) = gt1;
    elseif ~isnan(gt2)
        y_values(i) = gt2;
    else
        y_values(i) = NaN;
    end
end

% Add y column to groundtruth_rates
groundtruth_rates.y = y_values;

%% Remove groundtruth data before 2020/3/31
fprintf('=== Removing groundtruth data before 2020/3/31 ===\n');
cutoff_date = datetime('2020-03-31');
gt_rows_before = height(groundtruth_rates);
groundtruth_rates = groundtruth_rates(groundtruth_rates.Date >= cutoff_date, :);
gt_rows_after = height(groundtruth_rates);
gt_removed_rows = gt_rows_before - gt_rows_after;

fprintf('Removed %d groundtruth rows with dates before 2020/3/31. Groundtruth size: %d -> %d\n', ...
        gt_removed_rows, gt_rows_before, gt_rows_after);

% Now perform optimized RNA filling with precomputed indices
fprintf('Performing optimized RNA filling based on Ground Truth similarity...\n');

%% Precompute indices for optimization
fprintf('Precomputing indices for optimization...\n');
tic;

% 1. Create state indices mapping
state_indices_map = containers.Map();
for i = 1:height(new_dataset)
    state = new_dataset.State{i};
    if ~isKey(state_indices_map, state)
        state_indices_map(state) = [];
    end
    state_indices_map(state) = [state_indices_map(state), i];
end

% 2. Create groundtruth mapping for fast lookup
gt_map = containers.Map();
for i = 1:height(groundtruth_rates)
    key = sprintf('%s_%s', groundtruth_rates.State{i}, datestr(groundtruth_rates.Date(i), 'yyyy-mm-dd'));
    gt_map(key) = i;
end

% 3. Precompute RNA positive entries for each state
state_rna_positive = containers.Map();
states = keys(state_indices_map);
for s = 1:length(states)
    state = states{s};
    state_indices = state_indices_map(state);
    rna_positive = state_indices(new_dataset.RNA(state_indices) > 0);
    state_rna_positive(state) = rna_positive;
end

precompute_time = toc;
fprintf('Precomputation completed in %.2f seconds\n', precompute_time);

%% Optimized RNA filling
fprintf('Starting optimized RNA filling...\n');
rna_filled_count = 0;
filling_start_time = tic;

% Find all RNA=NaN entries to fill (missing data, not actual zeros)
rna_nan_indices = find(isnan(new_dataset.RNA));
fprintf('Found %d entries with missing RNA data to fill\n', length(rna_nan_indices));

for idx = 1:length(rna_nan_indices)
    i = rna_nan_indices(idx);
    current_state = new_dataset.State{i};
    current_date = new_dataset.Date(i);
    
    % Fast groundtruth lookup using precomputed map
    key = sprintf('%s_%s', current_state, datestr(current_date, 'yyyy-mm-dd'));
    if isKey(gt_map, key)
        gt_idx = gt_map(key);
        current_gt = groundtruth_rates.y(gt_idx);
        
        if ~isnan(current_gt)
            % Get precomputed RNA positive entries for this state
            if isKey(state_rna_positive, current_state)
                rna_positive_indices = state_rna_positive(current_state);
                
                min_diff = inf;
                best_rna = 0;
                
                % Look for similar GT values with RNA > 0
                for j = 1:length(rna_positive_indices)
                    entry_idx = rna_positive_indices(j);
                    entry_date = new_dataset.Date(entry_idx);
                    
                    % Fast groundtruth lookup for entry
                    entry_key = sprintf('%s_%s', current_state, datestr(entry_date, 'yyyy-mm-dd'));
                    if isKey(gt_map, entry_key)
                        entry_gt_idx = gt_map(entry_key);
                        entry_gt = groundtruth_rates.y(entry_gt_idx);
                        
                        if ~isnan(entry_gt)
                            diff = abs(entry_gt - current_gt);
                            if diff < min_diff
                                min_diff = diff;
                                best_rna = new_dataset.RNA(entry_idx);
                            end
                        end
                    end
                end
                
                % Fill RNA if we found a good match
                if best_rna > 0 && min_diff < inf
                    new_dataset.RNA(i) = best_rna;
                    rna_filled_count = rna_filled_count + 1;
                end
            end
        end
    end
    
    % Progress reporting
    if mod(idx, 100) == 0 || idx == length(rna_nan_indices)
        elapsed = toc(filling_start_time);
        progress = idx / length(rna_nan_indices) * 100;
        fprintf('Progress: %.1f%% (%d/%d) - Filled: %d - Elapsed: %.1fs\n', ...
                progress, idx, length(rna_nan_indices), rna_filled_count, elapsed);
    end
end

filling_time = toc(filling_start_time);
fprintf('Optimized RNA filling completed in %.2f seconds\n', filling_time);
fprintf('Total RNA filling time: %.2f seconds (precompute: %.2fs, filling: %.2fs)\n', ...
        precompute_time + filling_time, precompute_time, filling_time);
fprintf('RNA filling completed. Filled %d entries.\n', rna_filled_count);

%% Scaling the new dataset
vars = {'RNA', 'Precipitation', 'Temperature', 'Density', ...
        'ConfirmedRate', 'TestingVolume', 'TestingRate'};

scaled_dataset = new_dataset; % copy the original dataset

for v = 1:length(vars)
    vec = new_dataset.(vars{v});
    if strcmp(vars{v}, 'RNA')
        scaled = log(vec + 1);
    elseif strcmp(vars{v}, 'Precipitation')
        scaled = vec / 10;
    elseif strcmp(vars{v}, 'Temperature')
        scaled = vec / 20;
    elseif strcmp(vars{v}, 'Density')
        scaled = log(vec + 1) / 5;
    elseif strcmp(vars{v}, 'ConfirmedRate')
        scaled = 50 * sqrt(vec / 1e6);
    elseif strcmp(vars{v}, 'TestingVolume')
        scaled = 0.05 * (vec).^(1/3);
    elseif strcmp(vars{v}, 'TestingRate')
        scaled = 200 * vec / 1e6;
    end
    scaled_dataset.(vars{v}) = scaled;
end

% Define the key dates for alpha
date_threshold_1 = datetime('2021-08-31');  % 2021/8/31: alpha starts growing from 0
date_threshold_2 = datetime('2022-03-01');  % 2021/8/31 to 2022/3/1: alpha grows 0→1

% Initialize alpha
alpha = zeros(height(scaled_dataset), 1);

for i = 1:height(scaled_dataset)
    current_date = scaled_dataset.Date(i);
    if current_date <= date_threshold_1
        % Before 2021/8/31: alpha = 0
        alpha(i) = 0;
    elseif current_date > date_threshold_1 && current_date <= date_threshold_2
        % 2021/8/31 to 2022/3/1: Linear growth from 0 to 1
        alpha(i) = days(current_date - date_threshold_1) / days(date_threshold_2 - date_threshold_1);
    else
        % After 2022/3/1: Continue linear growth from 1 to 2
        days_after_threshold2 = days(current_date - date_threshold_2);
        days_to_reach_2 = days(date_threshold_2 - date_threshold_1); % Same duration to go from 1 to 2
        alpha(i) = min(2, 1 + days_after_threshold2 / days_to_reach_2);
    end
end

% Add to the dataset
scaled_dataset.alpha = alpha;

%% Add y column to scaled_dataset and remove rows with NaN y values
fprintf('=== Adding y column and cleaning data ===\n');

% Add y column to scaled_dataset by merging with groundtruth_rates
y_column = NaN(height(scaled_dataset), 1);
for i = 1:height(scaled_dataset)
    gt_idx = find(groundtruth_rates.Date == scaled_dataset.Date(i) & ...
                 strcmp(groundtruth_rates.State, scaled_dataset.State{i}));
    if ~isempty(gt_idx)
        y_column(i) = groundtruth_rates.y(gt_idx);
    end
end

scaled_dataset.y = y_column;

% Remove rows where y is NaN
rows_before = height(scaled_dataset);
scaled_dataset = scaled_dataset(~isnan(scaled_dataset.y), :);
rows_after = height(scaled_dataset);
removed_rows = rows_before - rows_after;

fprintf('Removed %d rows with NaN y values. Dataset size: %d -> %d\n', ...
        removed_rows, rows_before, rows_after);

%% Remove data before 2020/3/31
fprintf('=== Removing data before 2020/3/31 ===\n');
cutoff_date = datetime('2020-03-31');
rows_before_date_filter = height(scaled_dataset);
scaled_dataset = scaled_dataset(scaled_dataset.Date >= cutoff_date, :);
rows_after_date_filter = height(scaled_dataset);
removed_date_rows = rows_before_date_filter - rows_after_date_filter;

fprintf('Removed %d rows with dates before 2020/3/31. Dataset size: %d -> %d\n', ...
        removed_date_rows, rows_before_date_filter, rows_after_date_filter);

% Also remove rows with NaN in other important columns
nan_cols = {'RNA', 'Precipitation', 'Temperature', 'Density', ...
           'ConfirmedRate', 'TestingVolume', 'TestingRate', 'alpha'};
for col = nan_cols
    if ismember(col{1}, scaled_dataset.Properties.VariableNames)
        rows_before = height(scaled_dataset);
        scaled_dataset = scaled_dataset(~isnan(scaled_dataset.(col{1})), :);
        rows_after = height(scaled_dataset);
        if rows_before ~= rows_after
            fprintf('Removed %d rows with NaN in %s\n', rows_before - rows_after, col{1});
        end
    end
end

fprintf('Final dataset size: %d rows\n', height(scaled_dataset));

%% Scaling input2R.txt
numeric_vars = {'RNA','Precipitation','Temperature','Density','ConfirmedRate','TestingVolume','TestingRate'};
% Use the maximum value of each column as the range
range = max(scaled_dataset{:,numeric_vars}, [], 1);

% Make up random input2R data - adjusted to ~2x training data size
N_train_2 = 26000; % 13000 × 2 (maintain 2x ratio from original design) 
input2R_data = rand(N_train_2, length(range)) .* range; 
for i = 1:N_train_2
    input2R_data(i, :) = range .* rand(1, length(range));
end

% Transfer to a table
var_names = scaled_dataset.Properties.VariableNames;
input2R_table = array2table(input2R_data, 'VariableNames', numeric_vars);

%% Generate test1.csv - Based on scaled_dataset data quality filtering
fprintf('=== Generating test1.csv - Based on data quality filtering ===\n');

% Use the generated scaled_dataset data
scaled_data = scaled_dataset;

% Group by state
states = unique(scaled_data.State);
fprintf('scaled_dataset contains %d states\n', length(states));

test1_data = [];
selected_states = {};

% Define columns to check for quality (excluding alpha column)
quality_columns = {'RNA', 'Precipitation', 'Temperature', 'Density', 'ConfirmedRate', 'TestingVolume', 'TestingRate'};

for st = 1:length(states)
    state_code = states{st};
    state_data = scaled_data(strcmp(scaled_data.State, state_code), :);
    
    fprintf('Analyzing state %s: %d data rows\n', state_code, height(state_data));
    
    % Calculate missing values count per row (strictly equal to 0 values)
    missing_counts = sum(state_data{:, quality_columns} == 0, 2);
    
    % Find rows with missing values < 3
    quality_mask = missing_counts < 3;
    quality_dates = state_data.Date(quality_mask);
    
    fprintf('  High quality data rows: %d/%d (%.1f%%)\n', sum(quality_mask), height(state_data), sum(quality_mask)/height(state_data)*100);
    
    % Find the longest consecutive segment
    if ~isempty(quality_dates)
        quality_dates = sort(quality_dates);
        max_consecutive = find_longest_consecutive_days(quality_dates);
        
        fprintf('  Longest consecutive high quality days: %d\n', max_consecutive);
        
        if max_consecutive >= 50
            % Select the longest consecutive segment
            selected_dates = get_longest_consecutive_dates(quality_dates);
            selected_data = state_data(ismember(state_data.Date, selected_dates), :);
            
            fprintf('  Selected consecutive %d days of data\n', length(selected_dates));
            
            % Extract features and rearrange according to new format
            % New format: [Date, State, scaled_rna, scaled_precip, scaled_temp, scaled_density, scaled_confirmed, scaled_test_vol, scaled_test_rate, alpha]
            % Need to convert dates to string format for merging
            date_strings = datestr(selected_data.Date, 'yyyy-mm-dd');
            date_cell = cellstr(date_strings);
            rna_cell = num2cell(selected_data.RNA);
            precip_cell = num2cell(selected_data.Precipitation);
            temp_cell = num2cell(selected_data.Temperature);
            density_cell = num2cell(selected_data.Density);
            confirmed_cell = num2cell(selected_data.ConfirmedRate);
            testvol_cell = num2cell(selected_data.TestingVolume);
            testrate_cell = num2cell(selected_data.TestingRate);
            alpha_cell = num2cell(selected_data.alpha);
            
            features = [date_cell, selected_data.State, rna_cell, precip_cell, temp_cell, ...
                density_cell, confirmed_cell, testvol_cell, testrate_cell, alpha_cell];
            
            test1_data = [test1_data; features];
            selected_states{end+1} = state_code;
            
            fprintf('  State %s added to test1, total %d rows\n', state_code, size(features, 1));
        else
            fprintf('  State %s insufficient consecutive high quality days (<50), skipped\n', state_code);
        end
    else
        fprintf('  State %s has no high quality data, skipped\n', state_code);
    end
end

% If MA state exists, put it at the front
if any(strcmp(selected_states, 'MA'))
    new_test1_data = [];
    new_selected_states = {};
    
    state_row_counts = [];
    for i = 1:length(selected_states)
        state_code = selected_states{i};
        state_data = scaled_data(strcmp(scaled_data.State, state_code), :);
        missing_counts = sum(state_data{:, quality_columns} == 0, 2);
        quality_mask = missing_counts < 3;
        quality_dates = state_data.Date(quality_mask);
        selected_dates = get_longest_consecutive_dates(quality_dates);
        state_row_counts(i) = length(selected_dates);
    end
    
    ma_idx = find(strcmp(selected_states, 'MA'));
    if ~isempty(ma_idx)
        ma_start = sum(state_row_counts(1:ma_idx-1)) + 1;
        ma_end = ma_start + state_row_counts(ma_idx) - 1;
        ma_data = test1_data(ma_start:ma_end, :);
        new_test1_data = [new_test1_data; ma_data];
        new_selected_states{end+1} = 'MA';
        
        for i = 1:length(selected_states)
            if ~strcmp(selected_states{i}, 'MA')
                other_start = sum(state_row_counts(1:i-1)) + 1;
                other_end = other_start + state_row_counts(i) - 1;
                other_data = test1_data(other_start:other_end, :);
                new_test1_data = [new_test1_data; other_data];
                new_selected_states{end+1} = selected_states{i};
            end
        end
        
        test1_data = new_test1_data;
        selected_states = new_selected_states;
        
        fprintf('MA state data moved to front\n');
    end
end

fprintf('test1.csv generation completed: %d states, total %d data rows\n', length(selected_states), size(test1_data, 1));
fprintf('Selected states: %s\n', strjoin(selected_states, ', '));

%% Helper function: Find longest consecutive days
function max_consecutive = find_longest_consecutive_days(dates)
    if isempty(dates)
        max_consecutive = 0;
        return;
    end
    
    dates = sort(dates);
    max_consecutive = 1;
    current_consecutive = 1;
    
    for i = 2:length(dates)
        if days(dates(i) - dates(i-1)) == 1
            current_consecutive = current_consecutive + 1;
        else
            if current_consecutive > max_consecutive
                max_consecutive = current_consecutive;
            end
            current_consecutive = 1;
        end
    end
    
    if current_consecutive > max_consecutive
        max_consecutive = current_consecutive;
    end
end

%% Helper function: Get longest consecutive date segment
function selected_dates = get_longest_consecutive_dates(dates)
    if isempty(dates)
        selected_dates = [];
        return;
    end
    
    dates = sort(dates);
    max_consecutive = 1;
    max_start_idx = 1;
    current_consecutive = 1;
    current_start_idx = 1;
    
    for i = 2:length(dates)
        if days(dates(i) - dates(i-1)) == 1
            current_consecutive = current_consecutive + 1;
        else
            if current_consecutive > max_consecutive
                max_consecutive = current_consecutive;
                max_start_idx = current_start_idx;
            end
            current_consecutive = 1;
            current_start_idx = i;
        end
    end
    
    if current_consecutive > max_consecutive
        max_consecutive = current_consecutive;
        max_start_idx = current_start_idx;
    end
    
    selected_dates = dates(max_start_idx:max_start_idx + max_consecutive - 1);
end

%% Generate test2.csv - ENHANCED with weather data fallback
N = 100;  
ratio = 0.5:(1.5-0.5)/(N-1):1.5;
test2_date = datetime(2022,1,15);  % 2022年1月15日，alpha在增长阶段

if test2_date <= date_threshold_1
    base_alpha = 0;
elseif test2_date > date_threshold_1 && test2_date <= date_threshold_2
    base_alpha = days(test2_date - date_threshold_1) / days(date_threshold_2 - date_threshold_1);
else
    base_alpha = 1;
end

fprintf('Test2 date: %s, Alpha value: %.4f\n', datestr(test2_date), base_alpha);

% Use specific states: MA, AZ, NY
test2_states = {'MA', 'AZ', 'NY'};
fprintf('States selected for test2: %s\n', strjoin(test2_states, ', '));

test2_data = zeros(3*N*N, 8);  
row_idx = 1;

for st = 1:3
    state_code = test2_states{st};
    state_row = find(strcmp(st_info.Code, state_code));
    if isempty(state_row)
        fprintf('Warning: Cannot find info for state %s, skipping\n', state_code);
        continue;
    end
    population = st_info.Population(state_row);
    density = st_info.Density(state_row);
    
    base_idx = find(test_vol_dates_corrected == test2_date);
    conf_idx = find(confirmed_case.date == test2_date);
    
    if isempty(base_idx) || isempty(conf_idx)
        fprintf('Warning: No data found for state %s on %s, skipping\n', state_code, datestr(test2_date));
        continue;
    end
    
    base_test_vol = test_volume(state_row, base_idx);
    base_confirmed = confirmed_case{conf_idx, state_row + 1};
    
    % ENHANCED: Use weather data fallback logic for test2
    rna_idx = strcmp(RNA_data.State, state_code) & (RNA_data.Date == test2_date);
    if any(rna_idx)
        base_rna = mean(RNA_data.RNA(rna_idx));
        base_precip = mean(RNA_data.precipitation(rna_idx));
        base_temp = mean(RNA_data.temperature(rna_idx));
        fprintf('State %s: Using RNA data from training_set_new.csv\n', state_code);
    else
        base_rna = NaN;  % Mark as missing data
        
        if weather_data_cache.isKey(state_code)
            state_weather = weather_data_cache(state_code);
            format_date = datetime(test2_date,'Format','yyyy-MM-dd');
            matching_dates = state_weather(state_weather.Date == format_date, :);
            
            if isempty(matching_dates)
                base_precip = 0;
                base_temp = 0;
                fprintf('State %s: No weather data for %s, using defaults\n', state_code, datestr(test2_date));
            else
                base_precip = mean(matching_dates{:, "DailyAveragePrecipitation"});
                
                temp_col_names = {"DailyAverageTemperatureCalculated_F_", ...
                                 "DailyAverageTemperatureCalculatedF", ...
                                 "DailyAverageTemperatureCalculated", ...
                                 "DailyAverageTemperatureCalculated__F_"};
                
                base_temp = 0; 
                for col_idx = 1:length(temp_col_names)
                    try
                        base_temp = mean(matching_dates{:, temp_col_names{col_idx}});
                        break; 
                    catch
                        continue; 
                    end
                end
                fprintf('State %s: Using weather data fallback\n', state_code);
            end
        else
            base_precip = 0;
            base_temp = 0;
            fprintf('State %s: No weather cache, using defaults\n', state_code);
        end
    end
    
    % Check for NaN values and warn
    if isnan(base_rna)
        fprintf('Warning: State %s has NaN RNA data for %s\n', state_code, datestr(test2_date));
    end
    if isnan(base_precip) || isnan(base_temp)
        fprintf('Warning: State %s has NaN weather data for %s\n', state_code, datestr(test2_date));
    end
    
    for i = 1:N
        for j = 1:N
            test_vol = base_test_vol * ratio(i);
            confirmed = base_confirmed * ratio(j);
            
            scaled_rna = log(base_rna + 1);
            scaled_precip = base_precip / 10;
            scaled_temp = base_temp / 20;
            scaled_density = log(density + 1) / 5;
            scaled_confirmed = 50 * sqrt((confirmed/population*1e6) / 1e6);
            scaled_test_vol = 0.05 * (test_vol).^(1/3);
            scaled_test_rate = 200 * (test_vol/population*1e6) / 1e6;
            
            test2_data(row_idx,:) = [scaled_rna, scaled_precip, scaled_temp, scaled_density, ...
                scaled_confirmed, scaled_test_vol, scaled_test_rate, base_alpha];
            
            row_idx = row_idx + 1;
        end
    end
end

%% Write outputs
if ~isempty(test1_data)
    date_col = test1_data(:, 1);
    state_col = test1_data(:, 2);
    numeric_data = test1_data(:, 3:end);
    
    numeric_array = zeros(size(numeric_data, 1), size(numeric_data, 2));
    for i = 1:size(numeric_data, 2)
        numeric_array(:, i) = cell2mat(numeric_data(:, i));
    end
    
    test1_table = array2table(numeric_array, 'VariableNames', {'RNA', 'Precipitation', 'Temperature', ...
        'Density', 'ConfirmedRate', 'TestingVolume', 'TestingRate', 'alpha'});
    
    test1_table.Date = date_col;
    test1_table.State = state_col;
    
    test1_table = test1_table(:, [9, 10, 1:8]); % Date, State, then numeric columns
    
    writetable(test1_table, 'test1.csv');
else
    fprintf('Warning: test1_data is empty, no test1.csv generated\n');
end

dlmwrite('test2.csv', test2_data, 'delimiter', ',');

%% Save the Results
scaled_dataset.Date = datestr(scaled_dataset.Date, 'yyyy-mm-dd');
groundtruth_rates.Date = datestr(groundtruth_rates.Date, 'yyyy-mm-dd');

writetable(scaled_dataset, 'scaled_dataset.csv');
writetable(groundtruth_rates, 'groundtruth_rates.csv');
writetable(input2R_table, 'input2R.csv');

fprintf('\n=== Summary ===\n');
fprintf('Date range used: %s to %s\n', datestr(min(unique_combinations.Date)), datestr(max(unique_combinations.Date)));
fprintf('Total date-state combinations considered: %d (training_set_new + all 2020 dates for those states)\n', num_combinations);
fprintf('Rows with all-zero features skipped: %d\n', skipped_rows);
fprintf('Final dataset rows: %d\n', height(scaled_dataset));
fprintf('Data retention rate: %.1f%%\n', (height(scaled_dataset)/(num_combinations-skipped_rows))*100);
fprintf('Unique dates: %d\n', length(unique_dates));
fprintf('Unique states: %d (%s)\n', length(unique_states), strjoin(unique_states, ', '));
fprintf('Files generated: scaled_dataset.csv, groundtruth_rates.csv, input2R.csv, test1.csv, test2.csv\n'); 
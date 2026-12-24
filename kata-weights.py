#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
功能：此脚本可下载KataGo官网的所有权重文件，并支持使用第三方下载链接。
提示：当存在“./data/weights”目录时，将无提示下载文件到此目录；若文件大小和同名meta文件都与响应头中的信息一致则不会重复下载。

一、基本参数
1. 参数示例：AUTO，NEW，18b，b18，18b-new，18bs8526，b18s8526。仅以18b举例，其它块（block）数同理。
2. “AUTO”和“NEW”分别可以下载最强权重和最新权重。
3. 仅指定块数时将下载对应块数的最强权重（elo下限值最大）。
4. 块数后附加“-new”将下载指定块数中的最新权重。
5. 块数后附加s和采样数可下载指定权重。

二、特殊参数（加引号）
1. 支持正则表达式匹配特殊权重名称，表达式需要位于两条斜线中间，例如："/b18.*uec/"。多个结果时取最强结果。
2. 支持以 http/https 开头的下载链接。
3. 支持谷歌云端硬盘单个文件的分享链接和ID。 如果只有ID部分，需要以 id= 开头。
'''

import urllib.request
from urllib.parse import unquote
import gzip
import json
import re
import os
import sys
import subprocess
try:
    import lxml.html
    use_lxml = True
except:
    use_lxml = False
    from concurrent.futures import ThreadPoolExecutor

KATAGO_BACKEND = ""
if len(sys.argv) == 1:
    WEIGHT_FILE = 'AUTO'
elif len(sys.argv) == 2:
    WEIGHT_FILE = sys.argv[1]
elif len(sys.argv) == 3:
    WEIGHT_FILE = sys.argv[1]
    KATAGO_BACKEND = sys.argv[2].upper()
else:
    print('ERROR: too many arguments')
    sys.exit(1)
KATAGO_BACKEND = KATAGO_BACKEND.upper()
if KATAGO_BACKEND == "TRT":
    KATAGO_BACKEND = "TENSORRT"

def get_group1(pattern, string):
    re_result = re.search(pattern, string, re.IGNORECASE)
    if re_result and re_result.group(1):
        return re_result.group(1)
    else:
        return None

def get_resp(url, get_content=True):
    for i in range(2):
        try:
            user_agent = "Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
            headers = {'User-Agent': user_agent, 'Accept-Encoding': 'gzip'}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as response:
                if not get_content:
                    return response
                content_ = response.read()
                if response.headers.get('Content-Encoding') == 'gzip':
                    content_ = gzip.decompress(content_)
                return response, content_
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            sys.exit(1)
        except Exception as e:
            print(f"ERROR: {e}")
            if i == 1:
                sys.exit(1)
            print("Retrying...")
        except:
            raise

model_url = None
regexp = ''

# 特殊参数部分
if re.search(r'drive\.google\.com|^id=', WEIGHT_FILE, re.IGNORECASE) is not None:
    patterns = ['id=([^&/?]*)', '/file.*/d/([^&/?]*)']
    for pattern in patterns:
        file_id = get_group1(pattern, WEIGHT_FILE)
        if file_id is not None:
            break
    if file_id == None:
        print(f'ERROR: No match found for the file ID.')
        sys.exit(1)
    model_url = f'https://drive.usercontent.google.com/download?id={file_id}&confirm=t'
elif re.search('^http', WEIGHT_FILE, re.IGNORECASE):
    model_url = WEIGHT_FILE
elif re.search('^/.*/$', WEIGHT_FILE, re.IGNORECASE):
    regexp = get_group1('/(.*)/', WEIGHT_FILE)

BLOCK = None
SAMPLE = None
use_new = False

# 基本参数部分
if model_url == None and not regexp:
    if WEIGHT_FILE.upper() in ['AUTO', 'NEW']:
        if WEIGHT_FILE.upper() == 'NEW':
            url="https://katagotraining.org/api/networks/newest_training/?format=json"
        else:
            url="https://katagotraining.org/api/networks/get_strongest/?format=json"
        response, content_ = get_resp(url)
        info = json.loads(content_)
        model_url = info['model_file']
    else:
        BLOCK = get_group1('([0-9]+)b', WEIGHT_FILE)
        if BLOCK == None:
            BLOCK = get_group1('b([0-9]+)', WEIGHT_FILE)
            if BLOCK == None:
                BLOCK = get_group1('^([0-9]{1,2})(-new|s[0-9]+)?$', WEIGHT_FILE)
                if BLOCK == None:
                    print('ERROR: Block number matching failed.')
                    sys.exit(1)
        SAMPLE = get_group1('[bs]([0-9]{3,})', WEIGHT_FILE)
        if re.search('-new', WEIGHT_FILE, re.IGNORECASE):
            use_new = True
        if SAMPLE == None and not use_new:
            if BLOCK == '30':
                model_url = "https://github.com/lightvector/KataGo/releases/download/v1.4.5/g170-b30c320x2-s4824661760-d1229536699.bin.gz"

# 从官网获取下载链接
if model_url == None:
    if regexp:
        pattern = regexp
    elif SAMPLE:
        pattern = f'b{BLOCK}c.*s{SAMPLE}'
    else:
        pattern = f'b{BLOCK}c'
    compiled_re = re.compile(pattern, re.IGNORECASE)
    # 方法1，'lxml'模块可用时，使用'lxml'模块获取模型链接
    if use_lxml:
        url = "https://katagotraining.org/networks/"
        response, content_ = get_resp(url)
        # 解析 HTML 表格
        tree = lxml.html.fromstring(content_)
        table = tree.xpath('//table[@class="table mt-3"]')[0]
        max_lower_elo = -1
        i = 0
        # 遍历表格行
        for row in table.xpath('.//tr')[1:]:
            columns = row.xpath('.//td')
            model_name = columns[0].text.strip()
            if re.search(compiled_re, model_name) == None:
                continue
            i = i + 1
            if i > 100:
                break
            if use_new or SAMPLE:
                model_url = columns[3].xpath('.//a/@href')[0] if columns[3].xpath('.//a/@href') else None
                break
            elo_rating = columns[2].text.split()
            elo = float(elo_rating[0])
            uncertainty = float(elo_rating[2])
            lower_elo = round(elo - uncertainty, 1)
            if lower_elo < max_lower_elo:
                continue
            max_lower_elo = lower_elo
            model_url = columns[3].xpath('.//a/@href')[0]
    # 方法2，'lxml'模块不可用时，从api获取模型链接
    else:
        base_url = "https://katagotraining.org/api/networks/?format=json&page={}" #每页20个模型
        url = 'https://katagotraining.org/api/networks-for-elo/?format=json' #更新较慢
        response, content_ = get_resp(url)
        infos = json.loads(content_)
        numModels = len(infos)
        total_numPages = (numModels - 1) // 20 + 1
        start_page = 1
        for idx, info in enumerate(infos, 1):
            model_name = info['name']
            if re.search(compiled_re, model_name):
                start_page = (idx - 1) // 20 + 1
                break
        numPagesToSearch = 5 #第一个匹配到的模型所在的页面和之后的4页
        if use_new or SAMPLE:
            numPagesToSearch = 2
        if total_numPages - start_page + 1 < numPagesToSearch: #避免超出最大页数
            numPagesToSearch = total_numPages - start_page + 1
        urls = []
        for n in range(start_page, start_page + numPagesToSearch):
            urls.append(base_url.format(n))
        with ThreadPoolExecutor(max_workers=numPagesToSearch) as executor:
            futures = [executor.submit(get_resp, url) for url in urls] #多线程获取json
            max_lower_elo = -1
            for future in futures:
                response, content_ = future.result()
                infos = json.loads(content_)['results']
                for info in infos:
                    model_name = info['name']
                    if re.search(compiled_re, model_name) == None:
                        continue
                    if use_new or SAMPLE:
                        model_url = info['model_file']
                        break
                    lower_elo = info['log_gamma_lower_confidence']
                    if lower_elo < max_lower_elo:
                        continue
                    max_lower_elo = lower_elo
                    model_url = info['model_file']
                if (use_new or SAMPLE) and model_url:
                    break
if model_url == None:
    print(f'ERROR: No models matching "{pattern}" were found.')
    sys.exit(1)
print(f'model_url: {model_url}')

# 文件名处理
model_name = unquote(model_url.split("/")[-1].split("?")[0])
model_type = get_group1("(b[0-9]{1,3}c[0-9]{2,4}(?:x[0-9]+)?)", model_name)
if model_type == None:
    # 获取远程文件名
    response = get_resp(model_url, False)
    content_disposition = response.headers.get('Content-Disposition')
    if content_disposition:
        filename = None
        parts = content_disposition.split(";")
        for part in parts:
            if part.strip().startswith('filename='):
                filename = part.split('filename=')[-1].strip('"')
                try:
                    filename = filename.encode("iso8859-1").decode("utf-8")
                except:
                    pass
                break
            elif part.strip().startswith('filename*='): #filename*=<charset>'<language>'<encoded-value>
                filename = part.split('filename*=')[-1].strip('"')
                encoding = filename.split("'")[0] if filename.split("'")[0] else 'utf-8'
                filename = unquote(filename.split("'")[-1], encoding=encoding)
                break
        if filename:
            model_name = filename
            model_type = get_group1("(b[0-9]{1,3}c[0-9]{2,4}(?:x[0-9]+)?)", model_name)
print(f"model_name: {model_name}")
if model_type:
    base_name = model_type
else:
    base_name = 'my_model'
ext = get_group1(r"(bin\.gz|txt\.gz|bin|txt|gz)$", model_name)
if ext == None:
    ext = "gz"
    print("\033[33;1mWARN\033[0m: Invalid extension. The extension has been changed to gz, which may cause an error.")
model_path = f'./data/weights/{base_name}.{ext}'

# 下载
if not os.path.isdir('./data/weights'):
    model_path = f'{base_name}.{ext}'
    if os.path.isfile(model_path):
        confirmation = input(f'\033[7m"{model_path}" already exists. Overwrite it? (Y/N) \033[0m\n')
    else:
        confirmation = input(f'\033[7mThe file will be downloaded to "{model_path}". Continue? (Y/N) \033[0m\n')
    if not confirmation.lower() == "y":
        sys.exit(1)
command = f'wget --retry-on-host-error --retry-on-http-error=500 -T10 -t6 -L "{model_url}" -O {model_path}'
resp_h = get_resp(model_url, False).headers
size = int(resp_h.get('Content-Length', 0))
lm = resp_h.get('Last-Modified', '')
meta_file = model_path.split(ext)[0] + 'meta'
if lm:
    with open(meta_file, 'w') as f:
        f.write(f'Last-Modified: {lm}\n')
status = 0
# 比较文件大小和最后修改时间，都相同则不下载
if os.path.isfile(model_path) and os.path.isfile(meta_file):
    saved_size = os.path.getsize(model_path)
    saved_lm = ''
    for line in open(meta_file):
        k, _, v = line.partition(':')
        if k.strip().lower() == 'last-modified':
            saved_lm = v.strip()
    if size and size == saved_size and lm and lm == saved_lm:
        print('INFO: The file is already fully retrieved; nothing to do.\n')
    else:
        status = os.system(command)
else:
    status = os.system(command)
if not status == 0:
    print('ERROR: An error occurred during the download process.')
    sys.exit(1)

# 修改配置文件
if os.path.isfile('./change-config.sh') and os.path.isfile('./config/conf.yaml'):
    _ = os.system(f'sh ./change-config.sh {base_name} {model_path}')
cfg_path = './data/configs/default_gtp.cfg'
if os.path.isfile(cfg_path) and os.path.isfile("threads.json"):
    try:
        command = 'nvidia-smi --query-gpu=name --format=csv,noheader'
        GPU_NAME = subprocess.check_output(command, shell=True, universal_newlines=True, stderr=subprocess.DEVNULL).strip()
    except:
        GPU_NAME = None
    with open("threads.json", "r", encoding="utf-8") as f:
        json_data = json.load(f)
    numThreads = 0
    env_str = str(os.environ)
    for platform in json_data.keys():
        if re.search(platform, env_str, re.IGNORECASE):
            numThreads = json_data[platform].get(GPU_NAME, {}).get(KATAGO_BACKEND, {}).get(model_type)
            break
    if numThreads:
        _ = os.system(rf'sed -i -E "s/^(numSearchThreads =).*/\1 {numThreads}/" {cfg_path}')
        _ = os.system(f'sed -n "/^numSearchThreads/p" {cfg_path}')
    else:
        print('\033[43;30m WARN \033[0m No matching search threads found. Please modify the search threads manually.')

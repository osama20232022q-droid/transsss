from __future__ import annotations
import argparse, json, logging, os, re, shutil, tempfile, time
from pathlib import Path
import requests
from dotenv import load_dotenv
from engine import Gemini, TranslationError, QuotaError, translate_file, ROOT

logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
# Never log request URLs, API responses, filenames, source or translated patient data.
logging.getLogger('urllib3').setLevel(logging.CRITICAL)
load_dotenv(ROOT/'.env')
MAX_INPUT=19*1024**2; MAX_OUTPUT=49*1024**2
EXTENSIONS={'.pdf','.docx','.pptx','.png','.jpeg','.jpg','.txt'}
WORK=ROOT/'work'
NOTICE='هذا البوت للمحاضرات التعليمية العامة فقط. لا ترسل بيانات مرضى أو ملفات سرية. تُرسل النصوص وبعض صور الصفحات إلى Gemini، وقد تستخدم الخدمة المجانية المحتوى لتحسين منتجاتها. الترجمة ليست معتمدة للاستخدام السريري. أرسل /agree للموافقة ثم ارفع الملف كمستند.'

def settings():
    key=os.getenv('GEMINI_API_KEY',''); model=os.getenv('GEMINI_MODEL','').strip()
    if not key or not model:raise SystemExit('Set GEMINI_API_KEY and GEMINI_MODEL in environment/.env')
    glossary=json.loads((ROOT/'glossary.json').read_text(encoding='utf-8'))
    return Gemini(key,model,glossary,float(os.getenv('MIN_REQUEST_INTERVAL','5')),audit=os.getenv('SEMANTIC_AUDIT','1')=='1'),os.getenv('VISION','1')=='1',int(os.getenv('MAX_PAGES','80'))

class Telegram:
    def __init__(self,token):
        if not re.fullmatch(r'\d+:[A-Za-z0-9_-]+',token):raise SystemExit('Set BOT_TOKEN')
        self.base='https://api.telegram.org/bot'+token+'/'; self.filebase='https://api.telegram.org/file/bot'+token+'/';self.session=requests.Session()
    def call(self,method,data=None,files=None,timeout=50):
        r=self.session.post(self.base+method,data=data or {},files=files,timeout=(15,timeout))
        if r.status_code!=200:raise TranslationError(f'Telegram HTTP {r.status_code}')
        out=r.json()
        if not out.get('ok'):raise TranslationError('Telegram request failed')
        return out['result']
    def say(self,chat,text):return self.call('sendMessage',{'chat_id':chat,'text':text})
    def download(self,file_id,dst):
        f=self.call('getFile',{'file_id':file_id});path=f['file_path']
        if not re.fullmatch(r'[A-Za-z0-9_./-]+',path) or '..' in path:raise TranslationError('Invalid Telegram path')
        with self.session.get(self.filebase+path,stream=True,timeout=(15,90)) as r:
            if r.status_code!=200:raise TranslationError('Download failed')
            total=0
            with dst.open('wb') as out:
                for chunk in r.iter_content(65536):
                    total+=len(chunk)
                    if total>MAX_INPUT:raise TranslationError('Input exceeds 19 MiB limit')
                    out.write(chunk)
    def send_file(self,chat,path,caption=''):
        if path.stat().st_size>MAX_OUTPUT:raise TranslationError('Output exceeds Telegram 49 MiB safety limit')
        with path.open('rb') as f:self.call('sendDocument',{'chat_id':chat,'caption':caption},files={'document':(path.name,f)},timeout=120)

def clean_work():
    WORK.mkdir(mode=0o700,exist_ok=True)
    for p in WORK.iterdir():
        if p.is_dir() and p.name.startswith('job-') and not p.is_symlink():shutil.rmtree(p)

def safe_name(name):
    name=Path(name.replace('\\','/')).name; stem=Path(name).stem
    return re.sub(r'[^\w .-]','_',stem,flags=re.UNICODE)[:100].strip(' .') or 'Lecture'

def run_bot():
    token=os.getenv('BOT_TOKEN','');raw=os.getenv('ALLOWED_USER_IDS','').strip()
    allowed={int(x) for x in raw.split(',') if x.strip()}
    if not allowed and os.getenv('ID_SETUP_MODE')!='1':raise SystemExit('Set ALLOWED_USER_IDS. Use ID_SETUP_MODE=1 only to discover /id; uploads disabled.')
    tg=Telegram(token); tr,vision,max_pages=settings(); clean_work(); agreed=set(); last_job={};offset=None
    tg.call('deleteWebhook',{'drop_pending_updates':'false'});logging.info('Bot ready')
    while True:
        try:
            data={'timeout':25,'allowed_updates':json.dumps(['message'])}
            if offset is not None:data['offset']=offset
            updates=tg.call('getUpdates',data,timeout=40)
            for u in updates:
                offset=u['update_id']+1;m=u.get('message',{}); chat=m.get('chat',{});uid=m.get('from',{}).get('id')
                if chat.get('type')!='private' or not uid:continue
                cid=chat['id'];text=m.get('text','').split('@')[0].strip()
                if text=='/id':tg.say(cid,f'Telegram user ID: {uid}');continue
                if uid not in allowed:tg.say(cid,'هذا البوت خاص. الوصول غير مصرح.');continue
                if text in ('/start','/help'):tg.say(cid,NOTICE+'\nPDF, PPTX, DOCX, PNG, JPEG, TXT. الحد 19 MiB.');continue
                if text=='/agree':agreed.add(uid);tg.say(cid,'تمت الموافقة لهذه الجلسة. أرسل محاضرة عامة.');continue
                doc=m.get('document');photos=m.get('photo')
                if not doc and photos:
                    doc=dict(photos[-1],file_name='photo.jpg')
                if not doc:tg.say(cid,'أرسل الملف كمستند.');continue
                if uid not in agreed:tg.say(cid,NOTICE);continue
                ext=Path(doc.get('file_name','')).suffix.lower()
                if ext not in EXTENSIONS:tg.say(cid,'النوع غير مدعوم. DICOM وملفات المرضى محظورة في هذه النسخة.');continue
                if doc.get('file_size',0)>MAX_INPUT:tg.say(cid,'الملف أكبر من 19 MiB. قسّمه قبل الإرسال.');continue
                if time.monotonic()-last_job.get(uid,-10000)<15:tg.say(cid,'أرسل ملفاً واحداً في كل مرة.');continue
                last_job[uid]=time.monotonic();tg.say(cid,'بدأت الترجمة. سأحافظ على ترتيب الصفحات وأبلغك بأي جزء يحتاج مراجعة.')
                try:
                    with tempfile.TemporaryDirectory(prefix='job-',dir=WORK) as td:
                        p=Path(td);src=p/('input'+ext);out=p/(safe_name(doc.get('file_name','Lecture'))+'_AR'+ext)
                        tg.download(doc['file_id'],src); stamp=[0]
                        def progress(a,b):
                            if time.monotonic()-stamp[0]>20 or a==b:
                                stamp[0]=time.monotonic()
                                try:tg.say(cid,f'تمت معالجة {a}/{b} صفحة أو سلايد.')
                                except Exception:pass
                        review=translate_file(src,out,tr,progress,vision,max_pages)
                        tg.send_file(cid,out,'نسخة مترجمة — تحتاج مراجعة' if review.issues else 'نسخة مترجمة تعليمية — راجع المعلومات قبل الاعتماد.')
                        if review.issues:
                            report=p/'Review_AR.txt';review.write(report);tg.send_file(cid,report,'تقرير المراجعة: يتضمن التحذيرات وترجمة المواضع التي تعذر إدراجها. لا تعتبر الملف كاملاً بصرياً إذا توجد تحذيرات.')
                        logging.info('Job complete; review issues=%d',len(review.issues))
                except QuotaError:tg.say(cid,'حصة Gemini غير متاحة أو انتهت مؤقتاً. أعد المحاولة لاحقاً. لم أرسل ملفاً ناقصاً.');logging.warning('Quota failure')
                except Exception as exc:
                    message=str(exc) if isinstance(exc,TranslationError) else 'تعذر معالجة هذا النوع أو حدث خطأ في التخطيط.'
                    tg.say(cid,'تعذر إتمام الطلب: '+message);logging.warning('Job failed (%s)',type(exc).__name__)
        except KeyboardInterrupt:break
        except Exception as exc:logging.warning('Polling failure (%s)',type(exc).__name__);time.sleep(5)

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description='Educational medical file translator')
    parser.add_argument('--local',nargs=2,metavar=('INPUT','OUTPUT'),help='Translate local public educational file')
    parser.add_argument('--models',action='store_true',help='List Gemini models visible to your key')
    args=parser.parse_args()
    if args.models:
        key=os.getenv('GEMINI_API_KEY',''); url='https://generativelanguage.googleapis.com/v1beta/models'; params={'pageSize':100}
        if not key:raise SystemExit('Missing key')
        while True:
            r=requests.get(url,headers={'x-goog-api-key':key},params=params,timeout=30)
            if not r.ok:raise SystemExit(f'Gemini HTTP {r.status_code}')
            data=r.json()
            for m in data.get('models',[]):
                if 'generateContent' in m.get('supportedGenerationMethods',[]):print(m['name'].removeprefix('models/'))
            if not data.get('nextPageToken'):break
            params['pageToken']=data['nextPageToken']
    elif args.local:
        tr,vision,mp=settings();src,out=map(Path,args.local)
        if src.resolve()==out.resolve() or src.suffix.lower()!=out.suffix.lower():raise SystemExit('Choose a separate output with same extension')
        review=translate_file(src,out,tr,lambda a,b:print(a,b),vision,mp)
        if review.issues:review.write(out.with_suffix('.review.txt'))
    else:run_bot()

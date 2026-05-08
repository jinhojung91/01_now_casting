from onycom.configutil import ConfigUtil

class test:
       
    # 시스템 설정 정보경로
    configFilePath = './config.ini'
    
    # 시스템 설정 정보(DB 및 SQL) 파일 로드
    configUtil = ConfigUtil(configFilePath)
    
    # 시스템 설정 정보(DB 및 SQL) 파일 로드
    configUtil = ConfigUtil(configFilePath)
    
    # 시스템 설정정보 딕셔너리 얻기
    conf = configUtil.get_config_dict()
    
    url = conf['train_postgresql/host']
    port = conf['train_postgresql/port']
    user = conf['train_postgresql/user']
    pwd = conf['train_postgresql/password']
    schema = conf['train_postgresql/schema']
    
    # DB 연결 생성
    conn = 
    
    def __init__(self, configUtil:ConfigUtil, logUtil:LogUtil):
        self.conf = configUtil.get_config_dict()
        self.logUtil = logUtil

if __name__ == '__main__':

    # 설정파일 경로
    trigger.inform_workflow_manager(anal_ready_status)

